// nested_laplace_joint_multi.cpp
// cpp_nested_laplace_joint_multi: Rcpp entry for joint multi-likelihood
// nested Laplace with a list-of-blocks prior. A multi-block registry fit
// (tulpa_nested_laplace()) is its one-arm case.
//
// Any block in the list can be designated a "copy block" -- one of icar /
// bym2 / car_proper / rw1 / rw2 / ar1 / iid (the alpha-scaled
// eta contribution does not depend on the field being spatial). The copy block
// uses INLA `copy=` semantics: donor arms see one amplitude axis, the copy
// arm sees a second. Other blocks are shared identically across arms.
//
// The R-side primary spec is (sigma, alpha): sigma is the
// donor amplitude axis and alpha is the direct copy coefficient, so the copy
// arm's field amplitude is `alpha * sigma`. The R parser materializes the
// per-arm scaling by passing `sigma` in the donor column and `alpha * sigma`
// in the copy column of theta_grid. This kernel only sees two arm-scale
// columns (donor and copy) and is parameterization-agnostic: any R-side
// reparameterization that yields per-arm amplitudes on the same two columns
// works without changing the kernel.
//
// Block-spec input format (R side wraps this into the .NL_REGISTRY shape):
//   blocks_spec[[b]] = list(
//     type             : "icar" | "bym2" | "car_proper" |
//                        "rw1"  | "rw2"  | "ar1"        | "iid"
//     spatial_idx OR temporal_idx OR obs_idx : List of per-arm IntegerVectors
//                                              (length == n_arms)
//     n_spatial_units / n_times / n_units    : structural size
//     adj_row_ptr, adj_col_idx, n_neighbors  : (icar/bym2/car_proper only)
//     scale_factor (bym2 only)
//     cyclic (rw1 / rw2)
//   )
//
// theta_grid columns per block depend on whether the block is the copy block:
//   * Non-copy axes (default):
//       icar      : (tau,)
//       bym2      : (sigma, rho)
//       car_proper: (tau, rho_car)
//       rw1, rw2  : (tau,)
//       ar1       : (tau, rho)
//       iid       : (sigma,)
//   * Copy block (any of icar / bym2 / car_proper / rw1 / rw2 / ar1 / iid):
//       icar      : (sigma_donor, sigma_copy)
//       bym2      : (sigma_donor, sigma_copy, rho)
//       car_proper: (sigma_donor, sigma_copy, rho_car)
//       rw1, rw2  : (sigma_donor, sigma_copy)
//       ar1       : (sigma_donor, sigma_copy, rho)
//       iid       : (sigma_donor, sigma_copy)
// where the R side fills `sigma_donor = sigma`, `sigma_copy = alpha * sigma`
// before calling. The R-side parser is responsible for building theta_grid
// with the correct per-block layout; this kernel just reads the axes by
// offset.

#include "areal_input_check.h"    // check_areal_adjacency
#include "tulpa_stop.h"
#include "block_projector.h"       // projected fields (RSR, RTR)
#include "bym2_mixing.h"           // BYM2_RHO_EPS + the mixing amplitudes
#include "cell_coupling_registry.h"
#include "cell_curvature3.h"        // coupled-cell gamma_3 tensor contraction
#include "joint_hessian_pattern.h"
#include "laplace_core.h"
#include "laplace_re_priors.h"
#include "laplace_spatial_priors.h"
#include "laplace_spec_fit.h"       // unwrap_skew_idx
#include "laplace_temporal_priors.h"
#include "latent_block.h"
#include "nl_cell_cache.h"
#include "omp_threads.h"            // tulpa_parallel_for (serial route at one thread)
#include "nested_laplace_checkpoint.h"
#include "nested_laplace_joint_core.h"
#include "nested_laplace_joint_multi.h"
#include "nl_entry_inputs.h"        // nl_attach_fitted_eta_single_arm
#include "unit_precision_block.h"
#include "car_proper_block.h"
#include "constrained_structure_block.h"  // st_interaction
#include "field_block_priors.h"
#include "nested_laplace_joint_batch.h"   // fused batched scatter
#include "sparse_hessian.h"
#include "hsgp_block_factory.h"
#include "hsgp_sum.h"
#include "nngp_block_factory.h"
#include "hsgp_mo_block_factory.h"
#include "latent_factor_block_factory.h"
#include "latent_factor_marginal.h"
#include "mcar_block_factory.h"
#include "spde_block_factory.h"
#include "tgmrf_block_factory.h"
#include "hmc_car_proper.h"
#include "mem_budget.h"
#include "sysmem.h"
#include <Rcpp.h>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <functional>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

namespace {

// control$hessian's step curvature as R codes it: 0 observed ("lm" / "psd"),
// 1 expected ("fisher"), 2 auto.
tulpa::StepCurvature step_curvature_from_code(int code) {
    switch (code) {
    case 0: return tulpa::StepCurvature::Observed;
    case 1: return tulpa::StepCurvature::Expected;
    case 2: return tulpa::StepCurvature::Auto;
    default:
        tulpa::stop("step_curvature_mode must be 0, 1 or 2 (got %d).", {code});
    }
}

// The coupled-cell gamma_3 contraction for one joint solve.
// Snapshots the coupled arms' response pointers, family tags and the dispersion
// THIS solve runs at (`phi_override` when the caller holds a per-thread snapshot
// taken under the phi-sync critical; the shared `arms[k].phi` otherwise, which is
// what the serial dense path reads), so the returned closure cannot pick up a
// concurrent cell's dispersion. Built per solve for exactly that reason,
// alongside `cell_coupling_log_lik_fn`. `cell_rows` is the fit-scoped row
// inversion and is borrowed; it outlives every solve.
inline tulpa::CellCubic3Fn make_cell_cubic3(
    const tulpa::CellCouplingSpec*                    spec,
    const std::vector<int>&                           coupled_arms,
    const std::vector<std::vector<std::vector<int>>>& cell_rows,
    int                                               n_cells,
    const std::vector<tulpa::JointArm>&               arms,
    const double*                                     phi_override
) {
    tulpa::CellCurvature3Inputs in;
    in.spec         = spec;
    in.cell_rows    = &cell_rows;
    in.n_cells      = n_cells;
    in.coupled_arms = coupled_arms;
    const int K = static_cast<int>(coupled_arms.size());
    in.arm_y.resize(K);
    in.arm_n_trials.resize(K);
    in.arm_family.resize(K);
    in.arm_phi.resize(K);
    for (int kk = 0; kk < K; kk++) {
        const tulpa::JointArm& a = arms[coupled_arms[kk]];
        in.arm_y[kk]        = a.y.size()        > 0 ? REAL(a.y)            : nullptr;
        in.arm_n_trials[kk] = a.n_trials.size() > 0 ? INTEGER(a.n_trials)  : nullptr;
        in.arm_family[kk]   = a.family;
        in.arm_phi[kk]      = phi_override ? phi_override[kk] : a.phi;
    }
    return tulpa::build_cell_curvature3_tensor(std::move(in));
}

// Inner-thread budget for the joint nested-Laplace grid solve.
//
// The outer grid runs one cell per thread across `n_outer` workers. When the
// grid has fewer cells than the outer pool the surplus threads would idle --
// the long-pole (mode-region) cells finish single-threaded while the freed
// outer threads sit unused. Hand that surplus to the inner per-observation
// reduction (nested OpenMP) instead. The split is budget-respecting:
// outer_used * inner <= n_outer, so the total never exceeds the outer pool (no
// oversubscription), and it collapses to inner = 1 -- the previous behaviour --
// whenever the grid saturates the pool (n_grid >= n_outer). With outer
// parallelism off (n_outer <= 1) the pure inner path runs the caller's
// `n_threads`. Results are unchanged up to the floating-point summation order
// of the inner reduction (the documented threading invariant).
inline int joint_inner_thread_budget(int n_outer, int n_grid, int n_threads) {
    if (n_outer <= 1) return std::max(1, n_threads);     // outer off: pure inner
    const int outer_used = std::min(std::max(n_grid, 1), n_outer);
    return std::max(1, n_outer / outer_used);            // floor: total <= n_outer
}

// RAII enable of one extra OpenMP nesting level for the duration of a nested
// (outer grid x inner reduction) solve, restoring the prior limit on scope exit
// so the global setting is not left changed for unrelated regions. A no-op when
// `enable` is false or OpenMP is absent.
struct NestedOmpLevels {
#ifdef _OPENMP
    int prev_;
    bool active_;
    explicit NestedOmpLevels(bool enable)
        : prev_(omp_get_max_active_levels()), active_(enable && prev_ < 2) {
        if (active_) omp_set_max_active_levels(2);
    }
    ~NestedOmpLevels() { if (active_) omp_set_max_active_levels(prev_); }
#else
    explicit NestedOmpLevels(bool) {}
#endif
    NestedOmpLevels(const NestedOmpLevels&) = delete;
    NestedOmpLevels& operator=(const NestedOmpLevels&) = delete;
};

// Build a per-arm per-row closure (arm, row) -> element from an Rcpp::List of
// per-arm vectors of R type RTYPE. The closure captures the cached vectors so
// per-grid-point eta evaluation does not re-resolve the list each call.
template<int RTYPE>
inline std::function<typename Rcpp::traits::storage_type<RTYPE>::type(int, int)>
make_per_arm_vector_fn(
    const Rcpp::List& per_arm_list, int n_arms, const char* field_name,
    int block_index, const std::vector<tulpa::JointArm>* arms_ptr
) {
    using Elem = typename Rcpp::traits::storage_type<RTYPE>::type;
    if (static_cast<int>(per_arm_list.size()) != n_arms) {
        tulpa::stop("blocks_spec[[%d]]$%s must be a list of length n_arms (%d), got %d.",
                   {block_index + 1, field_name, n_arms,
                   static_cast<int>(per_arm_list.size())});
    }
    std::vector<Rcpp::Vector<RTYPE>> cache;
    cache.reserve(n_arms);
    for (int k = 0; k < n_arms; k++) {
        cache.push_back(Rcpp::as<Rcpp::Vector<RTYPE>>(per_arm_list[k]));
        // The closure reads cache[k_arm][i] for every row i of arm k with no
        // bounds check, so a vector shorter than that arm reads past the
        // allocation the first time a grid cell scatters those rows. The
        // guarantee is checked here, where the vector is taken, rather than
        // resting on the R producer alone.
        if (arms_ptr && k < static_cast<int>(arms_ptr->size()) &&
            cache[k].size() < (*arms_ptr)[k].N) {
            tulpa::stop("blocks_spec[[%d]]$%s[[%d]] holds %d entries but arm %d "
                       "has %d observations.", {block_index + 1, field_name,
                       k + 1, static_cast<int>(cache[k].size()), k + 1,
                       (*arms_ptr)[k].N});
        }
    }
    return [cache](int i, int k_arm) -> Elem {
        return cache[k_arm][i];
    };
}

// Per-arm row index closure from an Rcpp::List of per-arm IntegerVectors.
inline std::function<int(int, int)> make_per_arm_idx_fn(
    const Rcpp::List& per_arm_idx_list, int n_arms, const char* field_name,
    int block_index, const std::vector<tulpa::JointArm>* arms_ptr
) {
    return make_per_arm_vector_fn<INTSXP>(per_arm_idx_list, n_arms, field_name,
                                          block_index, arms_ptr);
}

// Per-arm per-row weight closure from the spec's `svc_weight` list of per-arm
// NumericVectors (areal SVC). Returns an empty std::function when the spec
// carries no svc_weight, so the block's row_weight stays unset (uniform
// weight 1).
inline std::function<double(int, int)> make_per_arm_row_weight_fn(
    const Rcpp::List& bs, int n_arms, int block_index,
    const std::vector<tulpa::JointArm>* arms_ptr
) {
    if (!bs.containsElementNamed("svc_weight") ||
        Rf_isNull(bs["svc_weight"])) {
        return std::function<double(int, int)>();
    }
    Rcpp::List w_list = bs["svc_weight"];
    return make_per_arm_vector_fn<REALSXP>(w_list, n_arms, "svc_weight",
                                           block_index, arms_ptr);
}

// Optional aliased fixed-effect column of a weighted (SVC / TVC) intrinsic
// block. A field seen through a per-observation weight (svc_weight) has its
// constant null direction aliased with the COEFFICIENT on the covariate it
// rides on, not the arm intercept: a constant added to the field shifts eta
// along that covariate's column, not uniformly. `svc_beta_offset` is the
// 0-based index of that coefficient within the arm's beta block, or -1 (== no
// fixed-effect counterpart) when the covariate has no main effect. Absent field
// => -1. Uniform blocks (no svc_weight) ignore it and keep the intercept fold.
// The number of walks a temporal block carries (panel data), 1 when the spec
// names none.
inline int joint_temporal_groups(const Rcpp::List& bs) {
    if (!bs.containsElementNamed("n_groups")) return 1;
    const int g = Rcpp::as<int>(bs["n_groups"]);
    if (g < 1) tulpa::stop("A temporal block's n_groups must be at least 1.");
    return g;
}

inline int read_svc_beta_offset(const Rcpp::List& bs) {
    if (!bs.containsElementNamed("svc_beta_offset") ||
        Rf_isNull(bs["svc_beta_offset"])) {
        return -1;
    }
    return Rcpp::as<int>(bs["svc_beta_offset"]);
}

// Centerer that removes a single-field intrinsic block's GLOBAL constant
// (whole-field mean, over every connected component) and folds it into
// coefficient `beta_offset`, so the driver's per-arm compensation
// (arm_scale * d_fac * amount into beta_start + beta_offset) keeps eta
// invariant. Only the global constant is removed; with L > 1 the L - 1 component
// contrasts stay in the field, identified by the data, while the precision
// augmentation keeps the prior proper over all L (mirrors icar_center_field on
// the sampler path). beta_offset 0 is the arm intercept (a uniformly-seen
// field); a weighted field passes the column of the covariate it rides on.
inline std::function<std::vector<tulpa::CenterFold>(Rcpp::NumericVector&)>
make_field_center_fn(int start, int size, int beta_offset) {
    return [start, size, beta_offset](Rcpp::NumericVector& x)
        -> std::vector<tulpa::CenterFold> {
        if (size <= 0) return {};
        double m = 0.0;
        for (int i = 0; i < size; i++) m += x[start + i];
        m /= size;
        for (int i = 0; i < size; i++) x[start + i] -= m;
        return { tulpa::CenterFold{beta_offset, m} };
    };
}

// Defensive check that a block's alias column really carries the weight the
// field is seen through, so a wrong beta_offset cannot silently shift eta.
//
// The fold's per-arm compensation (arm_scale * d_fac * amount into
// beta_start + beta_offset) cancels the removed level only when the design
// column X_k(., beta_offset) equals that weight on every arm the fold reaches.
// Where it does not, the returned latent vector's field / beta split stops
// reproducing the fitted eta, and fitted values or predictions computed from
// the mode are off by amount * d_fac * (X_k(i, beta_offset) - w_i) per row.
//
// `weight_list` is the per-arm svc_weight of a weighted (areal / temporal SVC)
// field, or nullptr for an unweighted one, whose weight is 1 on every row --
// so an unweighted fold requires column beta_offset to be the all-ones
// intercept. A weighted field is checked only on arms it contributes to (a
// weight that is identically zero there); an unweighted one reaches every arm
// carrying that column, which is exactly the set center_joint_blocks folds
// into. beta_offset < 0 (no fold) is not checked. Errors on the first mismatch.
inline void check_alias_column(
    int beta_offset, const std::vector<tulpa::ParsedArm>& parsed,
    int block_index, const std::string& what,
    const Rcpp::List* weight_list
) {
    if (beta_offset < 0) return;
    const int n_arms = static_cast<int>(parsed.size());
    for (int k = 0; k < n_arms; ++k) {
        const tulpa::ParsedArm& pa = parsed[k];
        if (pa.p == 0) continue;                      // arm takes no fold
        if (pa.predict_rows) continue;                // rows read, not fitted
        if (beta_offset >= pa.p) continue;            // arm lacks that column
        Rcpp::NumericVector w;
        int m = pa.X.nrow();
        if (weight_list) {
            w = Rcpp::as<Rcpp::NumericVector>((*weight_list)[k]);
            m = std::min(static_cast<int>(w.size()), m);
            bool any_nz = false;
            for (int i = 0; i < m; ++i) if (w[i] != 0.0) { any_nz = true; break; }
            if (!any_nz) continue;                    // field does not touch arm k
        }
        for (int i = 0; i < m; ++i) {
            const double wi  = weight_list ? w[i] : 1.0;
            const double xij = pa.X(i, beta_offset);
            if (std::abs(xij - wi) > tulpa::kAliasColumnTol * (1.0 + std::abs(wi))) {
                tulpa::stop("Block %d (%s): the centering constant folds into "
                           "coefficient %d, whose design column must carry the "
                           "field weight; arm %d obs %d has %g against %g. An "
                           "unweighted field folds into the all-ones intercept "
                           "and a weighted one into its covariate's own column, "
                           "so supply that column or pass -1 for no fold.",
                           {block_index + 1, what.c_str(), beta_offset, k + 1,
                           i + 1, xij, wi});
            }
        }
    }
}

// The per-arm projector of an areal block (`projector` on its spec), or null
// when the block reads its units through `spatial_idx`; arm k's row count is
// its observation count.
inline std::shared_ptr<std::vector<tulpa::ARows>> read_joint_block_projector(
    const Rcpp::List& bs, int n_arms, int size, int block_index,
    const std::string& type, const std::vector<tulpa::JointArm>* arms_ptr
) {
    if (!bs.containsElementNamed("projector") || Rf_isNull(bs["projector"]))
        return nullptr;
    if (!arms_ptr || static_cast<int>(arms_ptr->size()) != n_arms) {
        tulpa::stop("Block %d (type '%s'): a projector needs the arms' "
                   "observation counts.", {block_index + 1, type.c_str()});
    }
    Rcpp::IntegerVector n_obs(n_arms);
    for (int k = 0; k < n_arms; k++) n_obs[k] = (*arms_ptr)[k].N;
    return tulpa::read_block_projector(bs, n_obs, size, block_index, type);
}

// Centerer of a projected intrinsic field, placed where tulpa::projected_level()
// reads the field's level.
inline void install_projected_field_center(
    tulpa::LatentBlock& block, int start, int size,
    const std::vector<tulpa::ParsedArm>& parsed,
    const std::vector<tulpa::ARows>& rows_per_arm
) {
    const tulpa::ProjectedLevel level = tulpa::projected_level(
        rows_per_arm, [&parsed](int k, int i, double& x0) {
            const tulpa::ParsedArm& pa = parsed[k];
            if (pa.p == 0 || i >= pa.X.nrow()) return false;
            x0 = pa.X(i, 0);
            return true;
        });
    if (level == tulpa::ProjectedLevel::ABSENT) {
        block.center = make_field_center_fn(start, size, /*no fold=*/-1);
    } else if (level == tulpa::ProjectedLevel::INTERCEPT) {
        block.center = make_field_center_fn(start, size, /*intercept=*/0);
        tulpa::declare_level_constraint(block);
    }
}

// Install the identification centerer for a single-field intrinsic block,
// honoring an optional areal (SVC) / temporal (TVC) design weight.
// `uniform_center` is the block's no-weight centerer. When the block carries a
// weight its constant aliases with the covariate coefficient rather than the
// intercept: fold there when the caller declared the column (svc_beta_offset >=
// 0, verified against the design), otherwise install no centerer and let the
// precision augmentation identify the level in the field. Never fold a weighted
// field into the intercept, which would shift eta along the covariate column
// rather than uniformly.
//
// Both folds run through check_alias_column, so the unweighted path's implicit
// claim that coefficient 0 is the all-ones intercept is verified rather than
// assumed. This is the one place either centerer is installed, so every block
// type gets the check from here.
inline void install_field_center(
    tulpa::LatentBlock& block, const Rcpp::List& bs, int start, int size,
    const std::vector<tulpa::ParsedArm>& parsed, int block_index,
    std::function<std::vector<tulpa::CenterFold>(Rcpp::NumericVector&)>
        uniform_center,
    const std::vector<tulpa::ARows>* projector = nullptr
) {
    if (projector) {
        install_projected_field_center(block, start, size, parsed, *projector);
        return;
    }
    const std::string what = bs.containsElementNamed("type")
                             ? Rcpp::as<std::string>(bs["type"])
                             : std::string("field");
    const bool has_weight = bs.containsElementNamed("svc_weight") &&
                            !Rf_isNull(bs["svc_weight"]);
    if (!has_weight) {
        // The folding centerer carries the level it removes as the block's
        // level row (declare_level_constraint), weighted where the block
        // records level weights.
        check_alias_column(/*beta_offset=*/0, parsed, block_index, what, nullptr);
        tulpa::declare_level_constraint(block, block.level_weights);
        block.center = std::move(uniform_center);
        return;
    }
    const int off = read_svc_beta_offset(bs);
    if (off < 0) return;   // weighted, no counterpart: augmentation identifies it
    Rcpp::List weight_list = bs["svc_weight"];
    check_alias_column(off, parsed, block_index, what, &weight_list);
    block.center = make_field_center_fn(start, size, off);
    tulpa::declare_level_constraint(block);
}

// Per-arm amplitude dispatch for a copy block. axis_donor and axis_copy are
// column indices into theta_grid for this block's donor-arm and copy-arm
// amplitude axes respectively (set up by the R-side parser). Under the
// (sigma, alpha) reparameterization, the R side fills
// theta_grid[, axis_donor] = sigma and theta_grid[, axis_copy] = alpha*sigma
// before calling this kernel.
//
// The returned closure additionally multiplies by each arm's constant
// `field_coef` (parsed onto JointArm from the per-arm `field_coef_const`
// field) so per-arm constant multipliers compose cleanly on top of the
// hyperparam-driven copy axis. `arms_ptr` borrows the kernel's
// `std::vector<JointArm>`; the caller owns its lifetime for the duration of
// the outer-grid pass.
inline std::function<double(int, int)> make_copy_arm_scale_fn(
    int copy_arm, int axis_donor, int axis_copy,
    const Rcpp::NumericMatrix& theta_grid,
    const std::vector<tulpa::JointArm>* arms_ptr
) {
    return [copy_arm, axis_donor, axis_copy, theta_grid, arms_ptr](
        int k_arm, int k_grid) -> double {
        double base = (k_arm == copy_arm) ? theta_grid(k_grid, axis_copy)
                                          : theta_grid(k_grid, axis_donor);
        double fc = (arms_ptr ? (*arms_ptr)[k_arm].field_coef : 1.0);
        return base * fc;
    };
}

// Per-arm constant-multiplier arm_scale for the non-copy path. Used when
// some arm carries a `field_coef != 1` constant and no hyperparam axis is
// declared. The block's `d_fac` continues to carry sigma (or rolls it into
// the prior tau as before); this callback only injects the per-arm multiplier.
inline std::function<double(int, int)> make_field_coef_arm_scale_fn(
    const std::vector<tulpa::JointArm>* arms_ptr
) {
    return [arms_ptr](int k_arm, int /*k_grid*/) -> double {
        return arms_ptr ? (*arms_ptr)[k_arm].field_coef : 1.0;
    };
}

// Build the LatentBlock(s) for one block-spec entry in the joint multi-block
// driver. Returns the new latent_offset after appending the block's
// sub-vector(s) to the joint latent vector layout.
//
// `is_copy_block` toggles the copy-block parameterization for spatial types:
//   * unit-precision prior (tau = 1) with arm_scale carrying the per-arm
//     amplitudes (donor: sigma, copy: alpha * sigma under the (sigma, alpha)
//     reparam materialized R-side; see file header)
//   * 2 (icar) or 3 (bym2, car_proper) per-block axes
// For non-copy blocks, the standard single-arm parameterization is used
// (tau on the prior, no arm_scale, axes as in the single-arm registry).
// Grid-cell-local caches written in block.prep and read in block.log_prior /
// basis_eval live in tulpa::NlCellCache (nl_cell_cache.h): the joint grid
// driver runs block.prep lock-free across n_threads_outer and the coupled-
// cell scatter's tasks can be stolen by other team threads, so state is
// keyed by CELL id, not thread id.

int build_joint_blocks_of_type(
    const Rcpp::List& bs,
    const Rcpp::NumericMatrix& theta_grid,
    int axis0,
    int axis_count,
    int latent_offset,
    int n_arms,
    int block_index,
    bool is_copy_block,
    int copy_arm,
    std::vector<tulpa::LatentBlock>& blocks,
    const std::vector<tulpa::JointArm>* arms_ptr,
    bool any_nontrivial_field_coef,
    const std::vector<tulpa::ParsedArm>& parsed
) {
    std::string type = Rcpp::as<std::string>(bs["type"]);

    auto require_axes = [&](int needed) {
        if (axis_count != needed) {
            tulpa::stop("Block %d (type '%s'%s) expects %d axes, got %d",
                       {block_index + 1, type.c_str(),
                       is_copy_block ? ", copy" : "",
                       needed, axis_count});
        }
    };

    // The areal block types all hand their CSR triple to graph_partition and
    // then to a factory that walks it as raw offsets, so each validates it
    // through the shared boundary check first.
    auto check_adjacency = [&](const Rcpp::IntegerVector& adj_rp,
                               const Rcpp::IntegerVector& adj_ci,
                               const Rcpp::IntegerVector& n_nbr,
                               int size) {
        const std::string who =
            "Block " + std::to_string(block_index + 1) + " (type '" + type + "')";
        tulpa::check_areal_adjacency(adj_rp, adj_ci, n_nbr, size, who.c_str());
    };

    if (type == "icar") {
        int size = Rcpp::as<int>(bs["n_spatial_units"]);
        Rcpp::IntegerVector adj_rp = bs["adj_row_ptr"];
        Rcpp::IntegerVector adj_ci = bs["adj_col_idx"];
        Rcpp::IntegerVector n_nbr  = bs["n_neighbors"];
        check_adjacency(adj_rp, adj_ci, n_nbr, size);
        // Connected-component partition of the block's own graph: a replicated
        // CAR (`by =`) is L equal-size components, a genuine disconnected map is
        // unequal / non-contiguous components, and a connected field is the
        // trivial single component -- all read from the adjacency here, not from
        // an R-passed count.
        const tulpa::GraphPartition sp_part = tulpa::graph_partition(
            size, adj_rp.begin(), adj_ci.begin());
        int start = latent_offset;

        const auto projector = read_joint_block_projector(bs, n_arms, size,
                                                          block_index, type, arms_ptr);

        tulpa::LatentBlock block;
        block.start = start;
        block.size  = size;
        if (!projector)
            block.idx = make_per_arm_idx_fn(bs["spatial_idx"], n_arms,
                                            "spatial_idx", block_index, arms_ptr);

        if (is_copy_block) {
            require_axes(2);  // (sigma_donor, sigma_copy)
            block.d_fac = [](int) -> double { return 1.0; };
            block.arm_scale = make_copy_arm_scale_fn(
                copy_arm, axis0, axis0 + 1, theta_grid, arms_ptr);
        } else {
            require_axes(1);  // (tau,)
            block.d_fac = [](int) -> double { return 1.0; };
            // Non-copy ICAR: tau on the prior, no d_fac scaling. When any
            // arm carries a `field_coef != 1` constant, inject a per-arm
            // multiplier so sigma_arm = field_coef * sigma is honored. tau
            // already encodes sigma through the prior, so the field
            // amplitude that multiplies x is just field_coef.
            if (any_nontrivial_field_coef) {
                block.arm_scale = make_field_coef_arm_scale_fn(arms_ptr);
            }
        }
        block.contrib_kind = tulpa::BlockContribKind::INDEXED_SINGLE;
        // A copy block holds tau at 1, its amplitude riding arm_scale.
        tulpa::set_icar_block_priors(
            block, start, size,
            [is_copy_block, theta_grid, axis0](int k) {
                return is_copy_block ? 1.0 : theta_grid(k, axis0);
            },
            adj_rp, adj_ci, n_nbr, sp_part);
        if (projector) tulpa::apply_block_projector(block, projector);
        // Uniform ICAR: the global constant aliases with the arm intercept for
        // any number of components L, so it is folded into offset 0 and carried
        // as the block's level row; with L > 1 the L - 1 component contrasts stay
        // in the field, identified by the data and held proper by the precision
        // augmentation. A weighted (areal SVC) ICAR aliases with its covariate
        // coefficient instead; install_field_center routes both.
        install_field_center(
            block, bs, start, size, parsed, block_index,
            make_field_center_fn(start, size, /*intercept=*/0),
            projector.get());
        blocks.push_back(block);
        return start + size;
    }

    if (type == "mcar") {
        // Separable multivariate CAR: p areal fields sharing Sigma (x) Q^-1.
        // One coupled block spanning p*n latent; the p(p+1)/2 log-Cholesky axes
        // of Sigma are integrated by the outer grid. A copy block (the cover
        // hurdle's correlated field shared onto the positive arm) appends one
        // trailing `alpha` axis: the whole correlated field is copied to the
        // copy arm scaled by alpha (the cross-arm transfer), while Sigma (the
        // within-arm covariance among the fields) stays integrated as above.
        const int n = Rcpp::as<int>(bs["n_spatial_units"]);
        const int p = Rcpp::as<int>(bs["n_fields"]);
        const int m = p * (p + 1) / 2;
        require_axes(is_copy_block ? m + 1 : m);
        Rcpp::IntegerVector adj_rp = bs["adj_row_ptr"];
        Rcpp::IntegerVector adj_ci = bs["adj_col_idx"];
        Rcpp::IntegerVector nnbr   = bs["n_neighbors"];
        check_adjacency(adj_rp, adj_ci, nnbr, n);
        Rcpp::List ci_list = bs["spatial_idx"];     // length n_arms
        Rcpp::List fw_list = bs["field_weight"];     // length p, each n_arms
        std::vector<Rcpp::IntegerVector> cell_idx;
        cell_idx.reserve(n_arms);
        for (int k = 0; k < n_arms; ++k)
            cell_idx.push_back(Rcpp::as<Rcpp::IntegerVector>(ci_list[k]));
        std::vector<std::vector<Rcpp::NumericVector>> field_weight;
        field_weight.reserve(p);
        for (int a = 0; a < p; ++a) {
            Rcpp::List per_arm = fw_list[a];
            std::vector<Rcpp::NumericVector> v;
            v.reserve(n_arms);
            for (int k = 0; k < n_arms; ++k)
                v.push_back(Rcpp::as<Rcpp::NumericVector>(per_arm[k]));
            field_weight.push_back(std::move(v));
        }
        const int start = latent_offset;
        const int axis_alpha = is_copy_block ? axis0 + m : -1;
        // Per-field aliased fixed-effect column: field a's global constant is
        // folded into beta_offset[a] (intercept 0 for the all-ones field, the
        // covariate's column otherwise, -1 for no counterpart). Absent => empty
        // (all -1: the augmentation identifies every level in the field).
        std::vector<int> field_beta_offset;
        if (bs.containsElementNamed("field_beta_offset") &&
            !Rf_isNull(bs["field_beta_offset"])) {
            Rcpp::IntegerVector fbo = bs["field_beta_offset"];
            if ((int) fbo.size() != p)
                tulpa::stop("Block %d (type 'mcar'): field_beta_offset must have "
                           "length n_fields (%d), got %d.",
                           {block_index + 1, p, (int) fbo.size()});
            field_beta_offset.assign(fbo.begin(), fbo.end());
            // Verify each declared column matches that field's weight, so a
            // wrong offset cannot silently shift eta.
            for (int a = 0; a < p; ++a) {
                Rcpp::List w_a = Rcpp::as<Rcpp::List>(fw_list[a]);
                check_alias_column(field_beta_offset[a], parsed, block_index,
                                   "mcar field", &w_a);
            }
        }
        // Component partition of the per-field graph (a replicated MCAR is L
        // equal-size components, a disconnected map unequal ones), from the
        // shared adjacency rather than an R-passed count.
        const tulpa::GraphPartition sp_part = tulpa::graph_partition(
            n, adj_rp.begin(), adj_ci.begin());
        blocks.push_back(tulpa::make_mcar_block(
            start, n, p, axis0, theta_grid, std::move(cell_idx),
            std::move(field_weight), adj_rp, adj_ci, nnbr,
            is_copy_block ? copy_arm : -1, axis_alpha, sp_part,
            std::move(field_beta_offset)));
        return start + p * n;
    }

    if (type == "bym2") {
        int size = Rcpp::as<int>(bs["n_spatial_units"]);
        Rcpp::IntegerVector adj_rp = bs["adj_row_ptr"];
        Rcpp::IntegerVector adj_ci = bs["adj_col_idx"];
        Rcpp::IntegerVector n_nbr  = bs["n_neighbors"];
        check_adjacency(adj_rp, adj_ci, n_nbr, size);
        double scale_factor = bs.containsElementNamed("scale_factor") ?
            Rcpp::as<double>(bs["scale_factor"]) : 1.0;
        int phi_start   = latent_offset;
        int theta_start = phi_start + size;
        const tulpa::GraphPartition sp_part = tulpa::graph_partition(
            size, adj_rp.begin(), adj_ci.begin());
        // Per-component BYM2 scaling beyond the reference scale_factor (#902).
        const std::vector<double> node_prec = tulpa::read_node_prec(
            bs.containsElementNamed("node_prec") ? SEXP(bs["node_prec"])
                                                 : R_NilValue,
            size, "blocks_spec (bym2)");

        const auto projector = read_joint_block_projector(bs, n_arms, size,
                                                          block_index, type, arms_ptr);
        std::function<int(int, int)> idx_fn;
        if (!projector)
            idx_fn = make_per_arm_idx_fn(bs["spatial_idx"], n_arms,
                                         "spatial_idx", block_index, arms_ptr);

        std::function<double(int, int)> arm_scale_fn;
        std::function<double(int)>      d_fac_phi_fn;
        std::function<double(int)>      d_fac_theta_fn;

        if (is_copy_block) {
            require_axes(3);  // (sigma_donor, sigma_copy, rho)
            arm_scale_fn = make_copy_arm_scale_fn(
                copy_arm, axis0, axis0 + 1, theta_grid, arms_ptr);
            int axis_rho = axis0 + 2;
            d_fac_phi_fn = [axis_rho, theta_grid, scale_factor](int k_grid)
                -> double {
                double rho = theta_grid(k_grid, axis_rho);
                return tulpa::bym2_sd_structured(rho) * scale_factor;
            };
            d_fac_theta_fn = [axis_rho, theta_grid](int k_grid) -> double {
                double rho = theta_grid(k_grid, axis_rho);
                return tulpa::bym2_sd_unstructured(rho);
            };
        } else {
            require_axes(2);  // (sigma, rho) - single-arm BYM2 conventions
            // Shared block: sigma rolls into d_fac directly (no per-arm
            // scaling). Matches the single-block BYM2 kernel.
            int axis_sigma = axis0;
            int axis_rho   = axis0 + 1;
            d_fac_phi_fn = [axis_sigma, axis_rho, theta_grid, scale_factor](
                int k_grid) -> double {
                double sigma = theta_grid(k_grid, axis_sigma);
                double rho   = theta_grid(k_grid, axis_rho);
                return sigma * tulpa::bym2_sd_structured(rho) * scale_factor;
            };
            d_fac_theta_fn = [axis_sigma, axis_rho, theta_grid](int k_grid)
                -> double {
                double sigma = theta_grid(k_grid, axis_sigma);
                double rho   = theta_grid(k_grid, axis_rho);
                return sigma * tulpa::bym2_sd_unstructured(rho);
            };
            // When any arm has a `field_coef != 1` constant, the non-copy
            // BYM2 block still needs a per-arm multiplier on top of d_fac.
            if (any_nontrivial_field_coef) {
                arm_scale_fn = make_field_coef_arm_scale_fn(arms_ptr);
            }
        }

        tulpa::LatentBlock phi_block;
        phi_block.start = phi_start;
        phi_block.size  = size;
        phi_block.idx   = idx_fn;
        phi_block.d_fac = d_fac_phi_fn;
        if (arm_scale_fn)  phi_block.arm_scale  = arm_scale_fn;
        phi_block.contrib_kind = tulpa::BlockContribKind::INDEXED_SINGLE;
        tulpa::set_icar_block_priors(
            phi_block, phi_start, size, [](int) { return 1.0; },
            adj_rp, adj_ci, n_nbr, sp_part, node_prec);
        // BYM2's structured component aliases like a plain ICAR (uniform: arm
        // intercept; weighted areal SVC: the covariate coefficient). The
        // unstructured theta component below stays uncentred (proper N(0, I)).
        if (projector) tulpa::apply_block_projector(phi_block, projector);
        // A per-component-scaled field's level is its node_prec-weighted
        // mean (LatentBlock::level_weights); centre_intrinsic_level() sets the
        // weighted centerer and records the weights.
        bool level_weighted = false;
        for (std::size_t i = 1; i < node_prec.size(); i++)
            if (node_prec[i] != node_prec[0]) { level_weighted = true; break; }
        std::function<std::vector<tulpa::CenterFold>(Rcpp::NumericVector&)>
            phi_center = make_field_center_fn(phi_start, size, /*intercept=*/0);
        if (level_weighted) {
            tulpa::LatentBlock tmp;
            tmp.start = phi_start;
            tmp.size  = size;
            tulpa::centre_intrinsic_level(tmp, node_prec);
            phi_center = tmp.center;
            phi_block.level_weights = tmp.level_weights;
        }
        install_field_center(phi_block, bs, phi_start, size, parsed, block_index,
                             std::move(phi_center), projector.get());
        blocks.push_back(phi_block);

        tulpa::LatentBlock theta_block;
        theta_block.start = theta_start;
        theta_block.size  = size;
        theta_block.idx   = idx_fn;
        theta_block.d_fac = d_fac_theta_fn;
        if (arm_scale_fn)  theta_block.arm_scale  = arm_scale_fn;
        tulpa::set_unit_precision_block_priors(theta_block, theta_start, size);
        theta_block.contrib_kind = tulpa::BlockContribKind::INDEXED_SINGLE;
        theta_block.prior_kind   = tulpa::PriorFillKind::NONE;
        // No add_prior_pattern: prior is diagonal, builder adds it
        // unconditionally.
        // theta has no centering: prior is symmetric.
        if (projector) tulpa::apply_block_projector(theta_block, projector);
        blocks.push_back(theta_block);
        return theta_start + size;
    }

    if (type == "car_proper") {
        int size = Rcpp::as<int>(bs["n_spatial_units"]);
        Rcpp::IntegerVector adj_rp = bs["adj_row_ptr"];
        Rcpp::IntegerVector adj_ci = bs["adj_col_idx"];
        Rcpp::IntegerVector n_nbr  = bs["n_neighbors"];
        check_adjacency(adj_rp, adj_ci, n_nbr, size);
        int start = latent_offset;
        const auto projector = read_joint_block_projector(bs, n_arms, size,
                                                          block_index, type, arms_ptr);

        tulpa::LatentBlock block;
        block.start = start;
        block.size  = size;
        if (!projector)
            block.idx = make_per_arm_idx_fn(bs["spatial_idx"], n_arms,
                                            "spatial_idx", block_index, arms_ptr);
        block.d_fac = [](int) -> double { return 1.0; };

        // The two branches differ only in which theta_grid columns carry the
        // cell's (tau, rho) and in how the per-arm amplitude is applied; the
        // five prior callbacks are the shared proper-CAR set. Neither centers:
        // Q is full rank, so the field carries no null direction to identify
        // against the intercept, and `block_centered` on the fit reports that.
        int axis_rho_car;
        if (is_copy_block) {
            require_axes(3);  // (sigma_donor, sigma_copy, rho_car)
            // tau = 1: the donor / copy amplitudes ride arm_scale instead.
            axis_rho_car = axis0 + 2;
            block.arm_scale = make_copy_arm_scale_fn(
                copy_arm, axis0, axis0 + 1, theta_grid, arms_ptr);
            tulpa::set_car_proper_block_priors(
                block, start, size,
                [](int) { return 1.0; },
                [theta_grid, axis_rho_car](int k) {
                    return theta_grid(k, axis_rho_car);
                },
                adj_rp, adj_ci, n_nbr);
        } else {
            require_axes(2);  // (tau, rho_car) - single-arm conventions
            const int axis_tau = axis0;
            axis_rho_car = axis0 + 1;
            tulpa::set_car_proper_block_priors(
                block, start, size,
                [theta_grid, axis_tau](int k) { return theta_grid(k, axis_tau); },
                [theta_grid, axis_rho_car](int k) {
                    return theta_grid(k, axis_rho_car);
                },
                adj_rp, adj_ci, n_nbr);
            if (any_nontrivial_field_coef) {
                block.arm_scale = make_field_coef_arm_scale_fn(arms_ptr);
            }
        }
        block.contrib_kind = tulpa::BlockContribKind::INDEXED_SINGLE;
        block.prior_kind   = tulpa::PriorFillKind::ADJACENCY;
        if (projector) tulpa::apply_block_projector(block, projector);
        blocks.push_back(block);
        return start + size;
    }

    if (type == "rw1" || type == "rw2") {
        const int n_times = Rcpp::as<int>(bs["n_times"]);
        const int n_groups = joint_temporal_groups(bs);
        int size = n_groups * n_times;
        bool cyclic = (type == "rw1" || type == "rw2") &&
                      bs.containsElementNamed("cyclic") &&
                      Rcpp::as<bool>(bs["cyclic"]);
        int start = latent_offset;
        // A restricted temporal field reaches the observations through its
        // projector (A_k = S_k P_perp) in place of the time-index gather.
        const auto projector = read_joint_block_projector(bs, n_arms, size,
                                                          block_index, type, arms_ptr);

        tulpa::LatentBlock block;
        block.start = start;
        block.size  = size;
        if (!projector)
            block.idx = make_per_arm_idx_fn(bs["temporal_idx"], n_arms,
                                            "temporal_idx", block_index, arms_ptr);
        // Optional per-arm per-row design weight (temporal varying coefficient):
        // eta_i += svc_weight[[k]][i] * amplitude * f[time_i]. The areal
        // analogue of the icar/bym2/car_proper svc_weight; unset => uniform 1.
        block.d_fac = [](int) -> double { return 1.0; };

        // Copy block: unit-precision prior (tau = 1) with the per-arm
        // amplitude (donor: sigma, copy: alpha * sigma, materialized R-side)
        // riding on arm_scale -- identical machinery to the spatial copy
        // blocks, since the alpha-scaled eta contribution does not depend on
        // the field being spatial. Non-copy: tau on the prior off axis0, plus
        // the per-arm field_coef multiplier when some arm carries one.
        if (is_copy_block) {
            require_axes(2);  // (sigma_donor, sigma_copy)
            block.arm_scale = make_copy_arm_scale_fn(
                copy_arm, axis0, axis0 + 1, theta_grid, arms_ptr);
        } else {
            require_axes(1);  // (tau,)
            if (any_nontrivial_field_coef) {
                block.arm_scale = make_field_coef_arm_scale_fn(arms_ptr);
            }
        }
        // One walk per group; the field entry points carry the sum-to-zero
        // pin that identifies the level against the intercept. A copy block
        // pins at tau = 1 like the rest of its precision, the scale riding on
        // the copy coefficient.
        tulpa::set_temporal_block_priors(
            block, type, start, n_groups, n_times,
            [is_copy_block, theta_grid, axis0](int k) {
                return is_copy_block ? 1.0 : theta_grid(k, axis0);
            },
            [](int) { return 0.0; }, cyclic);
        block.contrib_kind = tulpa::BlockContribKind::INDEXED_SINGLE;
        block.prior_kind   = tulpa::PriorFillKind::ADJACENCY;
        if (projector) tulpa::apply_block_projector(block, projector);
        // Uniform RW folds its constant into the intercept; a temporal SVC (TVC)
        // aliases with the covariate coefficient instead; a projected walk's
        // level goes where its projector's row sums put it.
        install_field_center(block, bs, start, size, parsed, block_index,
                             make_field_center_fn(start, size, /*intercept=*/0),
                             projector.get());
        blocks.push_back(block);
        return start + size;
    }

    if (type == "ar1") {
        const int n_times = Rcpp::as<int>(bs["n_times"]);
        const int n_groups = joint_temporal_groups(bs);
        int size = n_groups * n_times;
        int start = latent_offset;
        const auto projector = read_joint_block_projector(bs, n_arms, size,
                                                          block_index, type, arms_ptr);

        tulpa::LatentBlock block;
        block.start = start;
        block.size  = size;
        if (!projector)
            block.idx = make_per_arm_idx_fn(bs["temporal_idx"], n_arms,
                                            "temporal_idx", block_index, arms_ptr);
        // Optional per-arm per-row design weight (temporal varying coefficient),
        // as for rw1/rw2 above; unset => uniform 1.
        block.d_fac = [](int) -> double { return 1.0; };

        // Copy block: unit-precision prior (tau = 1), per-arm amplitude on
        // arm_scale; the AR1 correlation rho moves to axis0 + 2 so the donor /
        // copy amplitude axes occupy axis0 / axis0 + 1 (the (sigma_donor,
        // sigma_copy, rho) layout, parallel to the spatial copy blocks).
        // Non-copy: (tau, rho) on axis0 / axis0 + 1, plus the per-arm
        // field_coef multiplier when set.
        int axis_rho;
        if (is_copy_block) {
            require_axes(3);  // (sigma_donor, sigma_copy, rho)
            block.arm_scale = make_copy_arm_scale_fn(
                copy_arm, axis0, axis0 + 1, theta_grid, arms_ptr);
            axis_rho = axis0 + 2;
        } else {
            require_axes(2);  // (tau, rho)
            if (any_nontrivial_field_coef) {
                block.arm_scale = make_field_coef_arm_scale_fn(arms_ptr);
            }
            axis_rho = axis0 + 1;
        }
        block.contrib_kind = tulpa::BlockContribKind::INDEXED_SINGLE;
        tulpa::set_temporal_block_priors(
            block, type, start, n_groups, n_times,
            [is_copy_block, theta_grid, axis0](int k) {
                return is_copy_block ? 1.0 : theta_grid(k, axis0);
            },
            [theta_grid, axis_rho](int k) { return theta_grid(k, axis_rho); },
            /*cyclic=*/false);
        if (projector) tulpa::apply_block_projector(block, projector);
        // AR1's precision is full rank for |rho| < 1, so the field level is
        // identified by the prior and nothing is centered, projected or not --
        // the same rule the proper-CAR branch above follows.
        blocks.push_back(block);
        return start + size;
    }

    if (type == "st_interaction") {
        // Knorr-Held space-time interaction: tau R over the S x T cells,
        // conditioned on the null-space rows A (constrained_structure_block.h).
        // One axis, tau.
        if (is_copy_block) {
            tulpa::stop("Block %d: copy semantics are not supported for "
                       "st_interaction blocks.", {block_index + 1});
        }
        require_axes(1);
        tulpa::nl_grid_axis_positive("st_interaction tau axis", theta_grid, axis0);
        const int size = Rcpp::as<int>(bs["n_latent"]);
        const std::vector<tulpa::LinearConstraintRow> rows =
            tulpa::read_constraint_rows(Rcpp::as<Rcpp::List>(bs["constr"]),
                                        size, "blocks_spec$constr");
        tulpa::LatentBlock block = tulpa::make_constrained_structure_block(
            latent_offset, size,
            make_per_arm_idx_fn(bs["obs_idx"], n_arms, "obs_idx", block_index,
                                arms_ptr),
            Rcpp::as<Rcpp::IntegerVector>(bs["S_p"]),
            Rcpp::as<Rcpp::IntegerVector>(bs["S_i"]),
            Rcpp::as<Rcpp::NumericVector>(bs["S_x"]),
            Rcpp::as<double>(bs["log_pdet"]), rows,
            [theta_grid, axis0](int k) { return theta_grid(k, axis0); });
        blocks.push_back(block);
        return latent_offset + size;
    }

    if (type == "iid") {
        int size = Rcpp::as<int>(bs["n_units"]);
        Rcpp::List obs_idx_list = bs["obs_idx"];
        int start = latent_offset;

        tulpa::LatentBlock block;
        block.start = start;
        block.size  = size;
        block.idx   = make_per_arm_idx_fn(obs_idx_list, n_arms,
                                            "obs_idx", block_index, arms_ptr);
        // Optional per-arm per-row design weight (random slope on a covariate
        // column): eta_i += svc_weight[k][i] * d_fac * arm_scale * u[obs_idx_i].
        // Mirrors the icar / rw1 SVC path; unset => weight 1, byte-identical to
        // the plain random-intercept iid block.

        // Copy block: the unit-precision prior is unchanged (an IID field is
        // already N(0, I)); the per-arm amplitude (donor: sigma, copy:
        // alpha * sigma) rides on arm_scale with d_fac = 1. Non-copy: sigma on
        // d_fac off axis0, plus the per-arm field_coef multiplier when set.
        if (is_copy_block) {
            require_axes(2);  // (sigma_donor, sigma_copy)
            block.d_fac = [](int) -> double { return 1.0; };
            block.arm_scale = make_copy_arm_scale_fn(
                copy_arm, axis0, axis0 + 1, theta_grid, arms_ptr);
        } else {
            require_axes(1);  // (sigma,)
            block.d_fac = [axis0, theta_grid](int k) -> double {
                return theta_grid(k, axis0);
            };
            if (any_nontrivial_field_coef) {
                block.arm_scale = make_field_coef_arm_scale_fn(arms_ptr);
            }
        }
        tulpa::set_unit_precision_block_priors(block, start, size);
        block.contrib_kind = tulpa::BlockContribKind::INDEXED_SINGLE;
        block.prior_kind   = tulpa::PriorFillKind::NONE;
        // No add_prior_pattern: prior is diagonal, builder adds it
        // unconditionally.
        // IID is anchored by the global per-arm intercepts; no centering.
        blocks.push_back(block);
        return start + size;
    }

    if (type == "miid") {
        // Multivariate IID: p coupled per-group coefficient
        // fields sharing a free cross-covariance Sigma -- the Q = I sibling of
        // mcar. One block over p * n_groups latent; the p(p+1)/2 log-Cholesky
        // axes of Sigma are integrated by the outer grid. A copy block appends
        // one trailing `alpha` axis (the whole correlated (intercept, slope)
        // field copied onto the copy arm scaled by alpha; Sigma stays the
        // within-arm covariance among the coefficients).
        const int n = Rcpp::as<int>(bs["n_groups"]);
        const int p = Rcpp::as<int>(bs["n_fields"]);
        const int m = p * (p + 1) / 2;
        require_axes(is_copy_block ? m + 1 : m);
        Rcpp::List gi_list = bs["obs_idx"];          // length n_arms (grouping)
        Rcpp::List fw_list = bs["field_weight"];      // length p, each n_arms
        std::vector<Rcpp::IntegerVector> group_idx;
        group_idx.reserve(n_arms);
        for (int k = 0; k < n_arms; ++k)
            group_idx.push_back(Rcpp::as<Rcpp::IntegerVector>(gi_list[k]));
        std::vector<std::vector<Rcpp::NumericVector>> field_weight;
        field_weight.reserve(p);
        for (int a = 0; a < p; ++a) {
            Rcpp::List per_arm = fw_list[a];
            std::vector<Rcpp::NumericVector> v;
            v.reserve(n_arms);
            for (int k = 0; k < n_arms; ++k)
                v.push_back(Rcpp::as<Rcpp::NumericVector>(per_arm[k]));
            field_weight.push_back(std::move(v));
        }
        const int start = latent_offset;
        const int axis_alpha = is_copy_block ? axis0 + m : -1;
        blocks.push_back(tulpa::make_miid_block(
            start, n, p, axis0, theta_grid, std::move(group_idx),
            std::move(field_weight), is_copy_block ? copy_arm : -1, axis_alpha));
        return start + p * n;
    }

    if (type == "tgmrf") {
        if (is_copy_block) {
            tulpa::stop("Block %d: copy semantics for tgmrf blocks are not "
                       "supported (spatial copy only on icar / "
                       "bym2 / car_proper).",
                       {block_index + 1});
        }
        // axis_count is allowed to vary; the C++ side never indexes
        // theta_grid for this block (Q_k is precomputed R-side).

        int size = Rcpp::as<int>(bs["n_latent"]);
        Rcpp::List obs_idx_list = bs["obs_idx"];
        auto obs_idx_fn = make_per_arm_idx_fn(obs_idx_list, n_arms,
                                                "obs_idx", block_index, arms_ptr);

        Rcpp::List Q_p_list = bs["Q_csc_p_per_grid"];
        Rcpp::List Q_i_list = bs["Q_csc_i_per_grid"];
        Rcpp::List Q_x_list = bs["Q_csc_x_per_grid"];
        Rcpp::NumericVector logdet_Q_v = bs["logdet_Q_per_grid"];
        Rcpp::NumericVector log_pi_v   = bs["log_prior_theta_per_grid"];
        Rcpp::List mu_list = bs.containsElementNamed("mu_per_grid")
            ? Rcpp::as<Rcpp::List>(bs["mu_per_grid"]) : Rcpp::List();

        tulpa::LatentBlock block = tulpa::make_tgmrf_block(
            latent_offset, size, obs_idx_fn,
            Q_p_list, Q_i_list, Q_x_list,
            logdet_Q_v, log_pi_v, mu_list,
            block_index
        );
        blocks.push_back(block);
        return latent_offset + size;
    }

    if (type == "nngp") {
        if (is_copy_block) {
            tulpa::stop("Block %d: copy semantics for NNGP blocks are not "
                       "supported (spatial copy only on icar / "
                       "bym2 / car_proper).",
                       {block_index + 1});
        }
        require_axes(2);  // (sigma2, phi_gp)
        tulpa::nl_grid_axis_positive("nngp sigma2 axis", theta_grid, axis0);
        tulpa::nl_grid_axis_positive("nngp phi_gp axis", theta_grid,
                                     axis0 + 1);
        const int n_spatial = Rcpp::as<int>(bs["n_spatial"]);
        const auto projector = read_joint_block_projector(
            bs, n_arms, n_spatial, block_index, type, arms_ptr);

        // Per-arm unit index and row count. A projected field reaches no unit
        // through the gather: every row of every arm reads 0 ("no field on
        // this row") until the projector replaces it.
        Rcpp::List sidx_per_arm(n_arms);
        Rcpp::IntegerVector n_obs_per_arm(n_arms);
        if (projector) {
            for (int k = 0; k < n_arms; k++) {
                n_obs_per_arm[k] = (*arms_ptr)[k].N;
                sidx_per_arm[k] = Rcpp::IntegerVector(n_obs_per_arm[k], 0);
            }
        } else {
            Rcpp::List given = bs["spatial_idx"];
            if (static_cast<int>(given.size()) != n_arms) {
                tulpa::stop("blocks_spec[[%d]]$spatial_idx must be a list of "
                           "length n_arms (%d), got %d.", {block_index + 1,
                           n_arms, static_cast<int>(given.size())});
            }
            for (int k = 0; k < n_arms; k++) {
                Rcpp::IntegerVector sidx = given[k];
                n_obs_per_arm[k] = (arms_ptr && k < static_cast<int>(arms_ptr->size()))
                                   ? (*arms_ptr)[k].N
                                   : static_cast<int>(sidx.size());
                sidx_per_arm[k] = sidx;
            }
        }
        tulpa::LatentBlock block = tulpa::make_nngp_block(
            latent_offset, n_spatial, sidx_per_arm, n_obs_per_arm, n_arms,
            block_index, Rcpp::as<int>(bs["nn"]), Rcpp::as<int>(bs["cov_type"]),
            Rcpp::as<Rcpp::NumericMatrix>(bs["coords"]),
            Rcpp::as<Rcpp::IntegerMatrix>(bs["nn_idx"]),
            Rcpp::as<Rcpp::NumericMatrix>(bs["nn_dist"]),
            Rcpp::as<Rcpp::IntegerVector>(bs["nn_order"]),
            /*axis_sigma2=*/axis0, /*axis_phi_gp=*/axis0 + 1, theta_grid);
        // The NNGP prior is proper and carries its own level, so nothing is
        // centred, projected or not.
        if (projector) tulpa::apply_block_projector(block, projector);
        blocks.push_back(block);
        return latent_offset + n_spatial;
    }

    if (type == "hsgp") {
        if (is_copy_block) {
            tulpa::stop("Block %d: copy semantics for HSGP blocks are not "
                       "supported (spatial copy only on icar / "
                       "bym2 / car_proper).",
                       {block_index + 1});
        }
        require_axes(2);  // (sigma2, lengthscale)
        tulpa::nl_grid_axis_positive("hsgp sigma2 axis", theta_grid, axis0);
        tulpa::nl_grid_axis_positive("hsgp lengthscale axis", theta_grid,
                                     axis0 + 1);

        int m_total = Rcpp::as<int>(bs["m_total"]);
        Rcpp::List phi_per_arm = bs["phi"];
        Rcpp::IntegerVector n_obs_per_arm = bs["n_obs_per_arm"];
        Rcpp::NumericVector eigenvalues = bs["eigenvalues"];

        tulpa::LatentBlock block = tulpa::make_hsgp_block(
            latent_offset, m_total,
            phi_per_arm, n_obs_per_arm, n_arms, block_index,
            eigenvalues,
            /*axis_sigma2=*/axis0,
            /*axis_ell=*/axis0 + 1,
            theta_grid,
            tulpa::priors::hsgp_kernel_from_spec(bs, "hsgp block"),
            bs.containsElementNamed("training_phi") ? bs["training_phi"] : R_NilValue,
            !bs.containsElementNamed("observation_space") || Rcpp::as<bool>(bs["observation_space"])
        );
        const int size = block.size;
        blocks.push_back(block);
        return latent_offset + size;
    }

    if (type == "hsgp_mo") {
        // Multi-output (co-regionalization) HSGP block.
        // First ship: K == n_arms == 2, with axes
        //   (sigma_1, sigma_2, rho, ell)
        // all raw (no log transform). See src/hsgp_mo_block_factory.h
        // for the full design rationale.
        if (is_copy_block) {
            tulpa::stop("Block %d: copy semantics are not supported for "
                       "hsgp_mo blocks (the K cross-output fields are the "
                       "shared latent; per-arm scaling lives in Sigma).",
                       {block_index + 1});
        }
        require_axes(4);  // (sigma_1, sigma_2, rho, ell)
        if (n_arms != 2) {
            tulpa::stop("Block %d (type 'hsgp_mo'): requires "
                       "n_arms == 2 (got %d).",
                       {block_index + 1, n_arms});
        }

        int m_total = Rcpp::as<int>(bs["m_total"]);
        Rcpp::List phi_per_arm = bs["phi"];
        Rcpp::IntegerVector n_obs_per_arm = bs["n_obs_per_arm"];
        Rcpp::NumericVector eigenvalues = bs["eigenvalues"];

        tulpa::LatentBlock block = tulpa::make_hsgp_mo_block(
            latent_offset, m_total, n_arms,
            phi_per_arm, n_obs_per_arm, block_index,
            eigenvalues,
            /*axis_sigma_1=*/axis0,
            /*axis_sigma_2=*/axis0 + 1,
            /*axis_rho=*/axis0 + 2,
            /*axis_ell=*/axis0 + 3,
            theta_grid,
            tulpa::priors::hsgp_kernel_from_spec(bs, "hsgp_mo block")
        );
        blocks.push_back(block);
        return latent_offset + n_arms * m_total;
    }

    if (type == "spde") {
        if (is_copy_block) {
            tulpa::stop("Block %d: copy semantics for SPDE blocks are not "
                       "supported (spatial copy only on icar / "
                       "bym2 / car_proper).",
                       {block_index + 1});
        }
        require_axes(2);  // (range, sigma)

        int n_mesh = Rcpp::as<int>(bs["n_mesh"]);
        Rcpp::List A_x_per_arm = bs["A_x"];
        Rcpp::List A_i_per_arm = bs["A_i"];
        Rcpp::List A_p_per_arm = bs["A_p"];
        Rcpp::IntegerVector n_obs_per_arm = bs["n_obs_per_arm"];
        Rcpp::NumericVector C0_diag = bs["C0_diag"];
        Rcpp::NumericVector G1_x   = bs["G1_x"];
        Rcpp::IntegerVector G1_i   = bs["G1_i"];
        Rcpp::IntegerVector G1_p   = bs["G1_p"];
        double nu = Rcpp::as<double>(bs["nu"]);

        bool use_rational = false;
        std::vector<double> rat_poles, rat_weights;
        if (bs.containsElementNamed("rational_poles") &&
            bs.containsElementNamed("rational_weights") &&
            !Rf_isNull(bs["rational_poles"]) &&
            !Rf_isNull(bs["rational_weights"])) {
            rat_poles   = Rcpp::as<std::vector<double>>(bs["rational_poles"]);
            rat_weights = Rcpp::as<std::vector<double>>(bs["rational_weights"]);
            use_rational = !rat_poles.empty();
        }

        tulpa::LatentBlock block = tulpa::make_spde_block(
            latent_offset, n_mesh,
            A_x_per_arm, A_i_per_arm, A_p_per_arm, n_obs_per_arm,
            n_arms, block_index,
            C0_diag, G1_x, G1_i, G1_p, nu,
            /*axis_range=*/axis0, /*axis_sigma=*/axis0 + 1, theta_grid,
            use_rational, rat_poles, rat_weights
        );
        blocks.push_back(block);
        return latent_offset + n_mesh;
    }

    if (type == "lf") {
        // Latent factor block: scores u in R^n_latent shared across arms,
        // one loading per arm from `first_arm` on, eta_i += u[obs_idx(i)] *
        // lambda[k_arm]. Several factors are several blocks, factor f
        // starting at arm f (lower-triangular loadings).
        if (is_copy_block) {
            tulpa::stop("Block %d: copy semantics are not supported for "
                       "latent factor blocks (the factor field IS the "
                       "shared latent; per-arm scaling lives in `lambda`).",
                       {block_index + 1});
        }
        // No outer-grid axes: the scores are integrated by the inner
        // Laplace, the loadings are latent coordinates of the inner solve.
        require_axes(0);

        int n_latent = Rcpp::as<int>(bs["n_latent"]);
        Rcpp::List obs_idx_list = bs["obs_idx"];
        auto obs_idx_fn = make_per_arm_idx_fn(obs_idx_list, n_arms,
                                                "obs_idx", block_index, arms_ptr);

        double sigma_lambda = bs.containsElementNamed("sigma_lambda")
                                  ? Rcpp::as<double>(bs["sigma_lambda"]) : 1.0;
        int first_arm = bs.containsElementNamed("first_arm")
                            ? Rcpp::as<int>(bs["first_arm"]) : 0;

        tulpa::LatentBlock block = tulpa::make_latent_factor_block(
            latent_offset, n_latent, n_arms, first_arm, obs_idx_fn,
            sigma_lambda, block_index
        );
        blocks.push_back(block);
        return latent_offset + block.size;
    }

    tulpa::stop("Unknown block type '%s' in cpp_nested_laplace_joint_multi",
               {type.c_str()});
    return latent_offset;
}

// Build one block-spec entry and install its optional per-row design weight.
//
// `svc_weight` (a list of per-arm weights, one per observation) turns the
// block into a varying coefficient: row i of arm k contributes
// svc_weight[[k]][i] * <the block's field at i> instead of the field itself.
// It is installed here rather than inside a type branch because the walkers
// apply it to every contribution kind -- an SPDE block reaching its mesh nodes
// through A is as weightable as an areal block reaching one cell -- and on
// every LatentBlock the entry appended (BYM2's two sub-fields alike).
int build_joint_blocks_from_spec(
    const Rcpp::List& bs,
    const Rcpp::NumericMatrix& theta_grid,
    int axis0,
    int axis_count,
    int latent_offset,
    int n_arms,
    int block_index,
    bool is_copy_block,
    int copy_arm,
    std::vector<tulpa::LatentBlock>& blocks,
    const std::vector<tulpa::JointArm>* arms_ptr,
    bool any_nontrivial_field_coef,
    const std::vector<tulpa::ParsedArm>& parsed
) {
    const std::size_t first = blocks.size();
    const int next_offset = build_joint_blocks_of_type(
        bs, theta_grid, axis0, axis_count, latent_offset, n_arms, block_index,
        is_copy_block, copy_arm, blocks, arms_ptr, any_nontrivial_field_coef,
        parsed);
    const auto row_weight = make_per_arm_row_weight_fn(bs, n_arms, block_index,
                                                       arms_ptr);
    if (row_weight) {
        for (std::size_t b = first; b < blocks.size(); b++) {
            blocks[b].row_weight = row_weight;
        }
    }
    return next_offset;
}

// Load each arm's per-cell dispersion for outer-grid cell `k_grid` onto the
// arm itself, the single-species driver's one column of `phi_table`.
inline void apply_phi_overrides_multi(
    std::vector<tulpa::JointArm>& arms,
    const tulpa::ArmGridTable& phi_table,
    int k_grid
) {
    for (size_t k = 0; k < arms.size(); k++) {
        if (phi_table.active(static_cast<int>(k))) {
            phi_table.load_cell(static_cast<int>(k), k_grid, &arms[k].phi);
        }
    }
}

// Per-cell fixed-effect covariance retention, extracted inside each cell's own
// solve. `fixed_block_p` is the leading latent block size; zero extracts
// nothing. The block is read under the cell's own constraint, which the solve
// supplies (stored_precision_constraint), so it is the covariance the fit's own
// posterior draws are generated from. `fixed_block_extra` (1-based latent indices past the fixed effects) widens the
// block to those coordinates as well.
inline tulpa::JointFixedBlockRequest parse_joint_fixed_block_request(
    int fixed_block_p, Rcpp::Nullable<Rcpp::IntegerVector> fixed_block_extra
) {
    tulpa::JointFixedBlockRequest req;
    if (fixed_block_p > 0) {
        req.p = fixed_block_p;
        if (fixed_block_extra.isNotNull()) {
            Rcpp::IntegerVector ex(fixed_block_extra);
            req.extra_idx.reserve(ex.size());
            for (int e = 0; e < ex.size(); e++) {
                if (ex[e] <= fixed_block_p) {
                    tulpa::stop("fixed_block_extra must index latent coordinates "
                               "past the %d fixed effects.", {fixed_block_p});
                }
                req.extra_idx.push_back(ex[e] - 1);
            }
        }
    }
    return req;
}

// The outer-grid layout fields every joint multi-block entry attaches to a grid
// result: the grid it was solved on, its per-block axis offsets, which blocks
// the reported modes were centred on, and the hard rows every cell's inner
// Gaussian is conditioned on (`constraint_cols`, read_constraint_rows' form),
// which a read of a stored precision takes with the cell's soft pins
// (`Q_soft_cols`, `Q_soft_D_per_grid`), and where each spec block's
// coefficients start in the latent vector (`block_latent_offsets`).
inline void attach_joint_grid_layout(
    Rcpp::List& out, const Rcpp::NumericMatrix& theta_grid,
    const Rcpp::IntegerVector& axis_offsets,
    const std::vector<tulpa::LatentBlock>& blocks,
    const Rcpp::IntegerVector& block_latent_offsets
) {
    out["theta_grid"]      = theta_grid;
    out["axis_offsets"]    = axis_offsets;
    out["block_latent_offsets"] = block_latent_offsets;
    out["block_centered"]  = tulpa::block_center_flags(blocks);
    out["constraint_cols"] =
        tulpa::write_constraint_rows(tulpa::collect_hard_constraints(blocks));
}

// Resolve the parallel (copy_blocks, copy_arms) vectors into a per-block map:
// entry b is the 0-based arm block b is copied onto, or -1 when b is not a copy
// block. A single -1 (or an empty pair) means "no copy".
//
// The copy arm reaches the block factories as an arm index and the block index
// selects the block it is written onto, so both ranges and the one-copy-per-
// block rule are checked here rather than at each entry point.
inline std::vector<int> resolve_copy_arm_of_block(
    const Rcpp::IntegerVector& copy_arms,
    const Rcpp::IntegerVector& copy_blocks,
    int n_blocks, int n_arms
) {
    if (copy_blocks.size() != copy_arms.size()) {
        tulpa::stop("copy_arms (%d) and copy_blocks (%d) must have equal length.",
                   {static_cast<int>(copy_arms.size()),
                   static_cast<int>(copy_blocks.size())});
    }
    std::vector<int> copy_arm_of_block(n_blocks, -1);
    for (int c = 0; c < copy_blocks.size(); c++) {
        const int cb = copy_blocks[c];
        const int ca = copy_arms[c];
        if (cb < 0) continue;  // no-copy sentinel
        if (cb >= n_blocks) {
            tulpa::stop("copy_block index (%d) out of range for B (%d).",
                       {cb, n_blocks});
        }
        if (ca < 0 || ca >= n_arms) {
            tulpa::stop("copy_arm index (%d) out of range for n_arms (%d).",
                       {ca, n_arms});
        }
        if (copy_arm_of_block[cb] >= 0) {
            tulpa::stop("block %d is marked as a copy block more than once.",
                       {cb + 1});
        }
        copy_arm_of_block[cb] = ca;
    }
    return copy_arm_of_block;
}

// Everything between the validated inputs and the assembled latent layout:
// map each copy block to the arm it copies, parse the per-arm designs, detect
// whether any arm carries a non-unit field coefficient, and build the
// LatentBlock vector one spec at a time. The fit, batch, prediction and debug entries
// share this layout construction.
//
// Fills `parsed`, `arms` and `blocks` in place; returns the joint latent
// dimension n_x, with the post-RE offset handed back through `n_x_after_re`.
static int build_joint_layout(
    const Rcpp::List&          arms_list,
    const Rcpp::List&          blocks_spec,
    const Rcpp::NumericMatrix& theta_grid,
    const Rcpp::IntegerVector& copy_arms,
    const Rcpp::IntegerVector& copy_blocks,
    const Rcpp::IntegerVector& axis_offsets,
    int B, int n_arms,
    std::vector<tulpa::ParsedArm>&   parsed,
    std::vector<tulpa::JointArm>&    arms,
    std::vector<tulpa::LatentBlock>& blocks,
    int& n_x_after_re,
    Rcpp::IntegerVector* block_latent_offsets = nullptr
) {
    std::vector<int> copy_arm_of_block =
        resolve_copy_arm_of_block(copy_arms, copy_blocks, B, n_arms);

    n_x_after_re = tulpa::parse_joint_arms(arms_list, parsed, arms);

    bool any_nontrivial_field_coef = false;
    for (const auto& a : arms) {
        if (std::abs(a.field_coef - 1.0) > 0.0) {
            any_nontrivial_field_coef = true;
            break;
        }
    }

    blocks.reserve(B);
    int latent_offset = n_x_after_re;
    const auto hsgp_sum = tulpa::hsgp_sum_indices(blocks_spec);
    Rcpp::IntegerVector hsgp_n_obs(n_arms);
    for (int k = 0; k < n_arms; ++k) hsgp_n_obs[k] = arms[k].N;
    // Where each spec block's coefficients start (0-based, B + 1 entries, the
    // last one n_x) and how wide each is. The builders decide a block's width
    // -- bym2 lays out two sub-fields, a tgmrf its own n_latent, the blocks of
    // an HSGP sum share one coefficient vector -- so the layout is reported from
    // here rather than re-derived in R.
    std::vector<int> starts(B + 1, 0), sizes(B, 0);
    int shared_start = -1, shared_size = 0;
    for (int b = 0; b < B; b++) {
        if (std::find(hsgp_sum.begin(), hsgp_sum.end(), b) != hsgp_sum.end()) {
            if (copy_arm_of_block[b] >= 0)
                tulpa::stop("Copy semantics are not supported for HSGP blocks.");
            if (b == hsgp_sum.front()) {
                shared_start = latent_offset;
                blocks.push_back(tulpa::make_hsgp_sum_block(latent_offset,
                    blocks_spec, hsgp_sum, axis_offsets, theta_grid, hsgp_n_obs));
                shared_size = blocks.back().size;
                latent_offset += shared_size;
            }
            starts[b] = shared_start;
            sizes[b]  = shared_size;
            continue;
        }
        Rcpp::List bs = blocks_spec[b];
        int axis0 = axis_offsets[b];
        int axis_count = axis_offsets[b + 1] - axis0;
        bool is_copy_b = (copy_arm_of_block[b] >= 0);
        starts[b] = latent_offset;
        latent_offset = build_joint_blocks_from_spec(
            bs, theta_grid, axis0, axis_count, latent_offset, n_arms, b,
            is_copy_b, copy_arm_of_block[b], blocks,
            &arms, any_nontrivial_field_coef, parsed
        );
        sizes[b] = latent_offset - starts[b];
    }
    starts[B] = latent_offset;
    if (block_latent_offsets) {
        *block_latent_offsets = Rcpp::IntegerVector(starts.begin(), starts.end());
        block_latent_offsets->attr("sizes") =
            Rcpp::IntegerVector(sizes.begin(), sizes.end());
    }
    return latent_offset;
}

} // namespace

// `screen_iters` is the number of inner Newton steps the cheap screening sweep
// takes per cell, read only when `prune_tol > 0`. Its engine default is
// tulpa::CHEAP_SCREEN_ITERS; the literal below restates it because an Rcpp
// attribute default has to be a literal.

// [[Rcpp::export]]
Rcpp::List cpp_nested_laplace_joint_multi(
    Rcpp::List          arms_list,
    Rcpp::IntegerVector copy_arms,        // 0-based copy arm per copy block
    Rcpp::IntegerVector copy_blocks,      // 0-based copy block index, parallel
    Rcpp::List          blocks_spec,
    Rcpp::NumericMatrix theta_grid,
    Rcpp::IntegerVector axis_offsets,
    int                 max_iter = 50,
    double              tol = 1e-6,
    int                 n_threads = 1,
    Rcpp::Nullable<Rcpp::NumericVector> x_init_nullable = R_NilValue,
    bool                store_Q = false,
    Rcpp::Nullable<Rcpp::List> phi_grid_per_arm = R_NilValue,
    int                 n_threads_outer = 1,
    Rcpp::Nullable<Rcpp::IntegerVector> tile_ids = R_NilValue,
    Rcpp::Nullable<Rcpp::IntegerVector> tile_pilot_cells = R_NilValue,
    double              prune_tol = 0.0,
    bool                force_sparse = false,
    std::string         cell_coupling_name = "separable",
    int                 hessian_pd_mode = 0,
    int                 step_curvature_mode = 0,
    int                 inner_refresh = 1,
    bool                progress = false,
    int                 progress_every = 0,
    double              progress_throttle = 0.0,
    std::string         progress_file = "",
    std::string         checkpoint_path = "",
    Rcpp::Nullable<Rcpp::NumericMatrix> x_init_per_cell = R_NilValue,
    bool                compute_skew = false,
    Rcpp::Nullable<Rcpp::IntegerVector> skew_idx = R_NilValue,
    int                 fixed_block_p = 0,
    Rcpp::Nullable<Rcpp::IntegerVector> fixed_block_extra = R_NilValue,
    Rcpp::Nullable<Rcpp::List> debias = R_NilValue,
    Rcpp::Nullable<Rcpp::List> cila = R_NilValue,
    int                 inner_sparse_override = 0,
    int                 screen_iters = 2,  // cheap-screen Newton steps per cell
    Rcpp::Nullable<Rcpp::NumericVector> screen_log_offset = R_NilValue,  // per-cell screen offset
    bool                compute_fitted_var = true,  // per-cell predictive variance of eta; see want_eta_var below
    bool                screen_only = false,  // return the screened surface, no full pass (run_nested_laplace_grid)
    bool                mean_shift = false  // every solved cell forms its leading-order mean shift (`inner_mean_shift`)
) {
    const tulpa::JointFixedBlockRequest fixed_block_req =
        parse_joint_fixed_block_request(fixed_block_p, fixed_block_extra);
    const tulpa::JointFixedBlockRequest* fixed_block_ptr =
        fixed_block_req.active() ? &fixed_block_req : nullptr;

    int n_arms = arms_list.size();
    int B = blocks_spec.size();
    if (axis_offsets.size() != B + 1) {
        tulpa::stop("axis_offsets must have length B+1 (got %d for B=%d)",
                   {static_cast<int>(axis_offsets.size()), B});
    }
    int total_axes = axis_offsets[B];
    if (theta_grid.ncol() != total_axes) {
        tulpa::stop("theta_grid must have %d columns (sum of axes), got %d",
                   {total_axes, static_cast<int>(theta_grid.ncol())});
    }
    int n_grid = theta_grid.nrow();

    std::vector<tulpa::ParsedArm> parsed;
    std::vector<tulpa::JointArm> arms;
    std::vector<tulpa::LatentBlock> blocks;
    int n_x_after_re;
    Rcpp::IntegerVector block_latent_offsets;
    build_joint_layout(arms_list, blocks_spec, theta_grid, copy_arms,
                       copy_blocks, axis_offsets, B, n_arms,
                       parsed, arms, blocks, n_x_after_re,
                       &block_latent_offsets);
    const tulpa::ArmGridTable phi_overrides = tulpa::parse_arm_grid_table(
        phi_grid_per_arm, n_arms, n_grid, 1, "phi_grid_per_arm");

    auto prep = [&arms, &phi_overrides](int k_grid) {
        apply_phi_overrides_multi(arms, phi_overrides, k_grid);
    };

    Rcpp::NumericVector x_init;
    if (x_init_nullable.isNotNull()) {
        x_init = Rcpp::as<Rcpp::NumericVector>(x_init_nullable);
    }

    // Optional per-cell warm-start matrix: an R [n_grid x n_x]
    // matrix flattened ROW-MAJOR for the grid driver (row k = cell k's warm
    // start). Unwrapped here (never hand a Nullable to a header); the driver
    // validates the size against n_grid * n_x and no-ops on a mismatch.
    std::vector<double> x_init_per_cell_vec;
    if (x_init_per_cell.isNotNull()) {
        Rcpp::NumericMatrix M(x_init_per_cell);
        const int nr = M.nrow(), nc = M.ncol();
        x_init_per_cell_vec.resize(static_cast<size_t>(nr) * nc);
        for (int k = 0; k < nr; k++)
            for (int j = 0; j < nc; j++)
                x_init_per_cell_vec[static_cast<size_t>(k) * nc + j] = M(k, j);
    }

    std::vector<int> tile_ids_vec;
    if (tile_ids.isNotNull()) {
        Rcpp::IntegerVector iv(tile_ids);
        // Empty IntegerVector is interpreted as "no tiles": every cell is
        // then warm-started from the single global pilot inside
        // run_nested_laplace_grid.
        if (iv.size() > 0) {
            if (iv.size() != n_grid) {
                tulpa::stop("tile_ids must have length n_grid (%d), got %d.",
                           {n_grid, static_cast<int>(iv.size())});
            }
            tile_ids_vec.assign(iv.begin(), iv.end());
        }
    }
    std::vector<int> tile_pilot_cells_vec;
    if (tile_pilot_cells.isNotNull()) {
        Rcpp::IntegerVector iv(tile_pilot_cells);
        if (iv.size() > 0) {
            tile_pilot_cells_vec.assign(iv.begin(), iv.end());
            for (int k : tile_pilot_cells_vec) {
                if (k < 0 || k >= n_grid) {
                    tulpa::stop("tile_pilot_cells entry %d out of range [0, %d).",
                               {k, n_grid});
                }
            }
        }
    }

    // Resolve the cell-coupling spec by name (Layer A registered the
    // separable default under "separable" so empty / default-named
    // calls succeed without consumer registration).
    std::shared_ptr<tulpa::CellCouplingSpec> cell_coupling_spec =
        tulpa::lookup_cell_coupling(cell_coupling_name);
    if (!cell_coupling_spec) {
        tulpa::stop("cell_coupling = \"%s\" is not registered.",
                   {cell_coupling_name.c_str()});
    }

    tulpa::JointPDMode pd_mode =
        (hessian_pd_mode == 1) ? tulpa::JointPDMode::PSD : tulpa::JointPDMode::LM;

    // Inner Newton step curvature (control$hessian; joint_pd_step.h). The
    // final mode-pass always uses Observed regardless.
    const tulpa::StepCurvature step_curvature =
        step_curvature_from_code(step_curvature_mode);

    // Build the reporter when either channel is wanted: the console line under
    // `progress` (the verbose/TTY channel), or the heartbeat file whenever
    // `progress_file` is set. A detached fit (progress = false) with a
    // progress_file still gets its file ETA -- the channel it exists for

    std::unique_ptr<tulpa_progress::GridProgress> gp;
    if (progress || !progress_file.empty()) {
        gp.reset(new tulpa_progress::GridProgress(
            "nested-laplace-joint", n_grid, progress_every, progress_throttle,
            progress_file, /*emit_console=*/progress));
    }

    // Grid-cell checkpoint/resume. Built only when the R
    // front door supplied a path. The fingerprint folds in everything that
    // changes a cell's result given its hyperparameter coordinate -- the arms
    // as the R front door built them, the axis layout, the solver settings, and the
    // latent structure itself (the whole blocks_spec plus the copy map) -- so
    // a resume onto a checkpoint written for different data, a different
    // adjacency or a different block layout errors rather than returning a
    // stale result. The per-cell key is the raw bytes of that cell's coordinate
    // (its theta_grid row plus any per-arm phi-grid value) and the payload the
    // call asks for (nl_cell_request_tag), so refinement-pass
    // cells append under their own keys and a resumed run hits every previously
    // completed cell regardless of order.
    // The per-cell linear predictor and its within-cell variance are the pair a
    // predictive read draws a replicate from (`.tulpa_eta_draws_grid()`), and
    // the predictor is attachable only at ONE arm -- a multi-arm fit has one
    // eta per arm and no single [n_grid x N] matrix to carry them in. So the
    // variance, a real per-cell solve sweep, is asked for exactly where the
    // mean it belongs to is stored, and `control$fitted_var` can still decline
    // it (gcol33/tulpa#850).
    const bool want_eta_var = compute_fitted_var && arms.size() == 1u;

    std::unique_ptr<tulpa::GridCheckpoint> ckpt;
    if (!checkpoint_path.empty()) {
        tulpa::Fingerprint fp;
        fp.fold_pod(max_iter);
        fp.fold_pod(tol);
        fp.fold_pod(hessian_pd_mode);
        fp.fold_pod(step_curvature_mode);
        fp.fold_pod(inner_refresh);
        fp.fold_pod(mean_shift);
        fp.fold_pod(total_axes);
        if (axis_offsets.size() > 0)
            fp.fold(&axis_offsets[0], axis_offsets.size() * sizeof(int));
        fp.fold_str(cell_coupling_name);
        // Every arm whole: the response and its trial counts, the design, the
        // offset, the observation weights, the fixed-effect prior, the
        // random-effect map and scale, the dispersions and the censoring or
        // truncation bounds each move every cell's mode and log-marginal.
        fp.fold_pod(n_arms);
        tulpa::fold_sexp(fp, arms_list);
        // The latent structure: adjacency, unit / time counts, type strings,
        // cyclic flags, the BYM2 mixing scale -- everything a block factory
        // reads off its spec, folded whole rather than field by field. The copy
        // map goes with it: promoting a block to a copy block changes every
        // cell's arm_scale and so every cell's result.
        tulpa::fold_sexp(fp, blocks_spec);
        if (copy_arms.size() > 0)
            fp.fold(&copy_arms[0], (std::size_t)copy_arms.size() * sizeof(int));
        if (copy_blocks.size() > 0)
            fp.fold(&copy_blocks[0],
                    (std::size_t)copy_blocks.size() * sizeof(int));

        // Per-cell coordinate keys: theta_grid row k ++ per-arm phi at k. Each
        // theta_grid column is contiguous (column-major, nrow == n_grid) so
        // add_axis reads it with stride 1; an arm with no phi override adds
        // nothing.
        tulpa::CellKeyBuilder kb(n_grid);
        for (int j = 0; j < total_axes; j++)
            kb.add_axis(theta_grid.begin() + (std::size_t)j * n_grid);
        for (int a = 0; a < n_arms; a++)
            if (phi_overrides.active(a))
                kb.add_axis(phi_overrides.values[a].data());
        kb.add_tag(tulpa::nl_cell_request_tag(want_eta_var, store_Q,
                                              compute_skew, skew_idx, debias,
                                              cila));
        ckpt.reset(new tulpa::GridCheckpoint(checkpoint_path, fp.value(),
                                             kb.take()));
    }

    std::vector<int> skew_idx_vec;
    const std::vector<int>* skew_idx_ptr =
        tulpa::unwrap_skew_idx(compute_skew, skew_idx, skew_idx_vec);
    tulpa::SubspaceDebiasOptions debias_opts;
    const tulpa::SubspaceDebiasOptions* debias_ptr =
        tulpa::unwrap_debias(debias, debias_opts);
    tulpa::CilaOptions cila_opts;
    const tulpa::CilaOptions* cila_ptr = tulpa::unwrap_cila(cila, cila_opts);


    Rcpp::List out = tulpa::run_multi_block_nested_laplace_joint(
        n_grid, arms, parsed, blocks, n_x_after_re,
        max_iter, tol, n_threads,
        /*store_modes=*/true, x_init,
        store_Q,
        prep,
        n_threads_outer,
        tile_ids_vec,
        tile_pilot_cells_vec,
        prune_tol,
        force_sparse,
        cell_coupling_spec,
        pd_mode,
        step_curvature,
        inner_refresh,
        gp.get(),
        ckpt.get(),
        x_init_per_cell_vec,
        compute_skew, skew_idx_ptr,
        fixed_block_ptr,
        debias_ptr,
        cila_ptr,
        inner_sparse_override,
        screen_iters,
        want_eta_var,
        tulpa::read_screen_offset(screen_log_offset),
        screen_only,
        mean_shift
    );
    // Per-cell eta at each cell's own mode. The driver leaves `modes` behind
    // but no linear predictor, so a fit through this entry carried nothing for
    // the grid-mixture predictive read to draw from (gcol33/tulpa#850). The
    // helper replays the driver's own eta accumulator, which reads the arm's
    // offset, `X`, the latent mode and each block's per-cell scaling -- not
    // `arm.phi`, the only thing the grid-level `prep` above rewrites, so the
    // per-block `prep` the helper runs is the whole contract it needs and the
    // driver populates those on this path exactly as on the sparse entry.
    tulpa::nl_attach_fitted_eta_single_arm(out, arms, parsed, blocks);
    attach_joint_grid_layout(out, theta_grid, axis_offsets, blocks,
                             block_latent_offsets);
    return out;
}

// ==========================================================================
// Batched multi-response entry. Mirrors the setup above
// (reusing parse_joint_arms + build_joint_blocks_from_spec, both in this TU)
// then routes to the fused batched driver. y_batch[[k]] is a [N_k x B] matrix
// (species columns) for data arms, R_NilValue for no-data arms (psi);
// phi_batch is [n_arms x B]. phi_grid_per_arm carries the per-arm dispersion
// axes crossed onto the outer grid: entry k is NULL (arm k keeps phi_batch) or
// an [n_grid x B] matrix, species s's dispersion at each outer-grid cell, so
// every species integrates its own dispersion nodes over the shared cell
// layout. hessian_pd_mode, step_curvature_mode, force_sparse and fixed_block_p
// mean what they mean on the single-species entry.
// Returns a length-B list; element s is what cpp_nested_laplace_joint_multi
// returns for species s's responses on the same grid. All-coupled families
// (occu_cover).
// ==========================================================================

// [[Rcpp::export]]
Rcpp::List cpp_nested_laplace_joint_multi_batch(
    Rcpp::List          arms_list,
    Rcpp::IntegerVector copy_arms,
    Rcpp::IntegerVector copy_blocks,
    Rcpp::List          blocks_spec,
    Rcpp::NumericMatrix theta_grid,
    Rcpp::IntegerVector axis_offsets,
    int                 n_batch,
    Rcpp::List          y_batch,
    Rcpp::NumericMatrix phi_batch,
    int                 max_iter = 200,
    double              tol = 1e-6,
    std::string         cell_coupling_name = "separable",
    bool                store_Q = true,
    Rcpp::Nullable<Rcpp::List> phi_grid_per_arm = R_NilValue,
    int                 hessian_pd_mode = 0,
    int                 step_curvature_mode = 0,
    bool                force_sparse = false,
    int                 fixed_block_p = 0,
    bool                compute_fitted_var = true,
    Rcpp::Nullable<Rcpp::IntegerVector> fixed_block_extra = R_NilValue
) {
    const tulpa::JointFixedBlockRequest fixed_block_req =
        parse_joint_fixed_block_request(fixed_block_p, fixed_block_extra);
    int n_arms = arms_list.size();
    int Bspec  = blocks_spec.size();
    if (axis_offsets.size() != Bspec + 1)
        tulpa::stop("axis_offsets must have length B+1.");
    int total_axes = axis_offsets[Bspec];
    if (theta_grid.ncol() != total_axes)
        tulpa::stop("theta_grid must have %d columns.", {total_axes});
    int n_grid = theta_grid.nrow();

    std::vector<tulpa::ParsedArm> parsed;
    std::vector<tulpa::JointArm> arms;
    std::vector<tulpa::LatentBlock> blocks;
    int n_x_after_re;
    Rcpp::IntegerVector block_latent_offsets;
    build_joint_layout(arms_list, blocks_spec, theta_grid, copy_arms,
                       copy_blocks, axis_offsets, Bspec, n_arms,
                       parsed, arms, blocks, n_x_after_re,
                       &block_latent_offsets);

    tulpa::BatchArmBuffers buf;
    buf.allocate(arms, n_batch);
    if ((int) phi_batch.nrow() != n_arms || (int) phi_batch.ncol() != n_batch)
        tulpa::stop("phi_batch must be [n_arms x n_batch].");
    for (int k = 0; k < n_arms; k++) {
        for (int s = 0; s < n_batch; s++)
            buf.phi[(std::size_t) k * n_batch + s] = phi_batch(k, s);
        SEXP yk = y_batch[k];
        if (Rf_isNull(yk)) continue;  // no-data arm (psi)
        Rcpp::NumericMatrix ym(yk);
        if ((int) ym.nrow() != arms[k].N || (int) ym.ncol() != n_batch)
            tulpa::stop("y_batch[[%d]] must be [N_k x n_batch].", {k + 1});
        buf.y[k].assign((std::size_t) arms[k].N * n_batch, 0.0);
        for (int s = 0; s < n_batch; s++)
            for (int i = 0; i < arms[k].N; i++)
                buf.y[k][(std::size_t) s * arms[k].N + i] = ym(i, s);

        // Trial counts are shared design, so this is the arm's own vector with
        // no species stride. Filling it is what makes CellResponse::n_trials()
        // readable at all on this path: both consumers take
        // `buf.n_trials[k].data()` or a null pointer, and a binomial spec
        // written against the documented CellResponse surface dereferences the
        // null.
        buf.n_trials[k].assign(arms[k].n_trials.begin(),
                               arms[k].n_trials.end());
    }
    buf.phi_grid = tulpa::parse_arm_grid_table(
        phi_grid_per_arm, n_arms, n_grid, n_batch, "phi_grid_per_arm");

    std::shared_ptr<tulpa::CellCouplingSpec> spec =
        tulpa::lookup_cell_coupling(cell_coupling_name);
    if (!spec)
        tulpa::stop("cell_coupling = \"%s\" not registered.",
                   {cell_coupling_name.c_str()});

    Rcpp::List res = tulpa::run_multi_block_nested_laplace_joint_batch(
        n_grid, n_batch, arms, parsed, blocks, n_x_after_re, buf,
        max_iter, tol, spec, store_Q,
        (hessian_pd_mode == 1) ? tulpa::JointPDMode::PSD : tulpa::JointPDMode::LM,
        step_curvature_from_code(step_curvature_mode),
        force_sparse,
        fixed_block_req.active() ? &fixed_block_req : nullptr,
        compute_fitted_var);
    for (int s = 0; s < n_batch; s++) {
        Rcpp::List sp = res[s];
        // The same per-cell predictor the single-species entry attaches, per
        // species. The helper replays the driver's own eta accumulator off that
        // species' `modes`, and reads the design, the offsets and each cell's
        // block scaling -- all shared across the batch -- so one call per
        // species is the whole difference. Without it this entry returned 15 of
        // the 17 fields it promises to reproduce (gcol33/tulpa#852).
        tulpa::nl_attach_fitted_eta_single_arm(sp, arms, parsed, blocks);
        attach_joint_grid_layout(sp, theta_grid, axis_offsets, blocks,
                                 block_latent_offsets);
        res[s] = sp;
    }
    return res;
}

// ==========================================================================
// Pattern correctness debug entry.
// ==========================================================================
// Parses arms_list + blocks_spec the same way cpp_nested_laplace_joint_multi
// does, then stops after build_joint_hessian_pattern and returns the joint
// Hessian sparsity pattern as a CSC triple (i, p, dim). R-side tests build
// a Matrix::sparseMatrix from it and assert exact pattern equality against
// hand-computed references.
//
// No Newton iteration, no scatter, no factorization ? pure pattern. Use
// theta_grid with a single dummy row when the block factory needs a
// theta_grid (axis_offsets must still cover the schema for each block
// type's prep callback to validate at parse time).

// The linear predictor of arm `arm` (0-based) as a linear map of the latent
// vector at each outer-grid cell in `cells` (0-based rows of `theta_grid`):
// eta = offset + A_k x, A_k returned as 1-based triplets (row, col, value),
// one list entry per cell. The arms and blocks are built from the inputs the
// fit was solved with, so `arms_list[[arm + 1]]` may be a pseudo-arm carrying
// new rows (its design, offset and random-effect index, and each block's
// per-arm entries for it); every row is walked by visit_joint_arm_row(), the
// walk the eta accumulator takes. A bilinear factor term is not a linear map
// of the latent vector and is refused.
// [[Rcpp::export]]
Rcpp::List cpp_joint_arm_loadings(
    Rcpp::List          arms_list,
    Rcpp::IntegerVector copy_arms,
    Rcpp::IntegerVector copy_blocks,
    Rcpp::List          blocks_spec,
    Rcpp::NumericMatrix theta_grid,
    Rcpp::IntegerVector axis_offsets,
    int                 arm,
    Rcpp::IntegerVector cells
) {
    const int n_arms = arms_list.size();
    const int B = blocks_spec.size();
    if (axis_offsets.size() != B + 1) {
        tulpa::stop("axis_offsets must have length B+1 (got %d for B=%d)",
                   {static_cast<int>(axis_offsets.size()), B});
    }
    if (arm < 0 || arm >= n_arms) tulpa::stop("`arm` out of range.");
    std::vector<tulpa::ParsedArm>   parsed;
    std::vector<tulpa::JointArm>    arms;
    std::vector<tulpa::LatentBlock> blocks;
    int n_x_after_re = 0;
    const int n_x = build_joint_layout(arms_list, blocks_spec, theta_grid,
                                       copy_arms, copy_blocks, axis_offsets,
                                       B, n_arms, parsed, arms, blocks,
                                       n_x_after_re);
    const int Bn = static_cast<int>(blocks.size());
    const tulpa::ParsedArm& pa = parsed[arm];
    const int N = arms[arm].N;
    Rcpp::NumericVector offset(N, 0.0);
    if (pa.offset.size() == N) {
        for (int i = 0; i < N; i++) offset[i] = pa.offset[i];
    }
    std::vector<std::vector<double>> d_eff(Bn, std::vector<double>(n_arms, 0.0));
    std::vector<double>                basis_scratch;
    std::vector<std::pair<int,double>> multi_scratch;
    Rcpp::List out(cells.size());
    for (int c = 0; c < cells.size(); c++) {
        const int k = cells[c];
        if (k < 0 || k >= theta_grid.nrow()) tulpa::stop("cell out of range.");
        for (int b = 0; b < Bn; b++) {
            if (blocks[b].prep && !blocks[b].prep(k)) {
                tulpa::stop("Block %d is infeasible at cell %d.", {b + 1, k + 1});
            }
            const double s = blocks[b].arm_scale
                             ? blocks[b].arm_scale(arm, k) : 1.0;
            d_eff[b][arm] = s * blocks[b].d_fac_at(k);
        }
        std::vector<int> ri, ci;
        std::vector<double> vx;
        for (int i = 0; i < N; i++) {
            visit_joint_arm_row(
                pa, arm, i, blocks, k, d_eff, basis_scratch, multi_scratch,
                [&](int col, double v) {
                    if (v == 0.0) return;
                    ri.push_back(i + 1); ci.push_back(col + 1); vx.push_back(v);
                },
                [&](int, int, double) {
                    tulpa::stop("A latent-factor block enters the predictor "
                               "bilinearly and has no linear loading.");
                });
        }
        Rcpp::NumericVector residual(N);
        for (int b = 0; b < Bn; ++b) if (blocks[b].prediction_residual) {
            for (int i = 0; i < N; ++i) {
                const double d = d_eff[b][arm] * tulpa::block_row_weight(blocks[b], i, arm);
                residual[i] += d * d * blocks[b].prediction_residual(arm, k, i);
            }
        }
        out[c] = Rcpp::List::create(
            Rcpp::Named("i") = Rcpp::wrap(ri), Rcpp::Named("j") = Rcpp::wrap(ci),
            Rcpp::Named("x") = Rcpp::wrap(vx), Rcpp::Named("residual") = residual);
    }
    return Rcpp::List::create(Rcpp::Named("loadings") = out,
                              Rcpp::Named("offset") = offset,
                              Rcpp::Named("n_x") = n_x);
}

// [[Rcpp::export]]
Rcpp::List cpp_test_joint_pattern(
    Rcpp::List          arms_list,
    Rcpp::IntegerVector copy_arms,
    Rcpp::IntegerVector copy_blocks,
    Rcpp::List          blocks_spec,
    Rcpp::NumericMatrix theta_grid,
    Rcpp::IntegerVector axis_offsets
) {
    int n_arms = arms_list.size();
    int B = blocks_spec.size();
    if (axis_offsets.size() != B + 1) {
        tulpa::stop("axis_offsets must have length B+1 (got %d for B=%d)",
                   {static_cast<int>(axis_offsets.size()), B});
    }
    std::vector<tulpa::ParsedArm>   parsed;
    std::vector<tulpa::JointArm>    arms;
    std::vector<tulpa::LatentBlock> blocks;
    int n_x_after_re = 0;
    int n_x = build_joint_layout(arms_list, blocks_spec, theta_grid,
                                 copy_arms, copy_blocks, axis_offsets,
                                 B, n_arms, parsed, arms, blocks,
                                 n_x_after_re);

    tulpa::SparseHessianBuilder H_builder;
    tulpa::build_joint_hessian_pattern(parsed, arms, blocks, n_x, H_builder);

    // Return CSC triples. col_ptr has length n+1; row_idx has length nnz.
    // R-side converts to Matrix::sparseMatrix(i = row_idx + 1, p = col_ptr,
    // dims = c(n_x, n_x)) for a lower-triangle pattern matrix.
    Rcpp::IntegerVector col_ptr(H_builder.col_ptr.begin(),
                                 H_builder.col_ptr.end());
    Rcpp::IntegerVector row_idx(H_builder.row_idx.begin(),
                                 H_builder.row_idx.end());
    return Rcpp::List::create(
        Rcpp::Named("n_x")     = n_x,
        Rcpp::Named("nnz")     = H_builder.nnz,
        Rcpp::Named("col_ptr") = col_ptr,
        Rcpp::Named("row_idx") = row_idx
    );
}

// ==========================================================================
// Joint log-posterior + gradient debug entry (FD gate).
// ==========================================================================
// Builds the same arms + blocks as cpp_nested_laplace_joint_multi but at a
// FIXED single grid point (row k_grid of theta_grid), evaluates the joint
// log-posterior at a supplied latent vector x, and returns its analytic
// gradient. The gradient is the production per-obs/prior scatter's `grad`,
// which is exactly d/dx of the returned `logpost`, so a central finite
// difference of `logpost` reproduces `grad` to ~1e-4.
//
// `sparse` selects which of the two scatters is gated. FALSE runs
// scatter_arm_obs_joint_multi, which resolves a block only through `idx` and
// so handles INDEXED_SINGLE alone -- any other block kind is refused rather
// than dropped. TRUE runs scatter_arm_obs_joint_multi_sparse, which dispatches
// on all four contribution kinds and is the scatter every hsgp / mcar / miid /
// spde / tgmrf / lf fit actually runs (blocks_require_sparse routes them
// there). eta is assembled by the kind-dispatching accumulator on both paths,
// so on a pure-INDEXED_SINGLE spec the two differ only in the scatter and can
// be pinned to each other.
//
// No cell coupling. The areal SVC row_weight is exercised here so a per-row
// weighted ICAR block's gradient wrt the field latent z and wrt a beta can be
// FD-verified.

// [[Rcpp::export]]
Rcpp::List cpp_test_joint_logpost_grad(
    Rcpp::List          arms_list,
    Rcpp::IntegerVector copy_arms,
    Rcpp::IntegerVector copy_blocks,
    Rcpp::List          blocks_spec,
    Rcpp::NumericMatrix theta_grid,
    Rcpp::IntegerVector axis_offsets,
    Rcpp::NumericVector x,
    int                 k_grid = 0,
    bool                sparse = false
) {
    int n_arms = arms_list.size();
    int B = blocks_spec.size();
    if (axis_offsets.size() != B + 1) {
        tulpa::stop("axis_offsets must have length B+1 (got %d for B=%d)",
                   {static_cast<int>(axis_offsets.size()), B});
    }
    if (k_grid < 0 || k_grid >= theta_grid.nrow()) {
        tulpa::stop("k_grid (%d) out of range for theta_grid rows (%d).",
                   {k_grid, static_cast<int>(theta_grid.nrow())});
    }

    std::vector<tulpa::ParsedArm>   parsed;
    std::vector<tulpa::JointArm>    arms;
    std::vector<tulpa::LatentBlock> blocks;
    int n_x_after_re = 0;
    int n_x = build_joint_layout(arms_list, blocks_spec, theta_grid,
                                 copy_arms, copy_blocks, axis_offsets,
                                 B, n_arms, parsed, arms, blocks,
                                 n_x_after_re);
    if (x.size() != n_x) {
        tulpa::stop("x has length %d but the joint latent dimension is %d.",
                   {static_cast<int>(x.size()), n_x});
    }

    const int Bn = static_cast<int>(blocks.size());
    // The dense scatter resolves a block only through `idx`, so INDEXED_SINGLE
    // is the one kind it sees. Refuse the others rather than dropping them: a
    // dropped block leaves a logpost and a gradient for the model WITHOUT it,
    // and a finite difference of that logpost reproduces that gradient, so the
    // gate would report agreement on a model no fit solves. Every fit carrying
    // such a block runs the sparse kernel (blocks_require_sparse), which
    // `sparse = TRUE` gates.
    if (!sparse) {
        for (int b = 0; b < Bn; b++) {
            if (blocks[b].contrib_kind !=
                tulpa::BlockContribKind::INDEXED_SINGLE) {
                tulpa::stop("Block %d is not INDEXED_SINGLE, and the dense joint "
                           "scatter cannot resolve it. Pass sparse = TRUE to "
                           "gate the scatter a fit carrying this block runs.",
                           {b + 1});
            }
        }
    }

    for (const auto& b : blocks) {
        if (b.prep && !b.prep(k_grid)) {
            tulpa::stop("block prep reported infeasible at k_grid=%d.", {k_grid});
        }
    }

    tulpa::JointArmSpecs specs = tulpa::build_joint_arm_specs(arms);

    // eta per arm at x, through the kind-dispatching accumulator, so every
    // block contributes on both paths. On a pure-INDEXED_SINGLE spec this is
    // the same sum the dense driver forms.
    std::vector<Rcpp::NumericVector> etas;
    etas.reserve(n_arms);
    for (const auto& a : arms) etas.emplace_back(a.N, 0.0);

    std::vector<std::vector<double>> d_eff(Bn, std::vector<double>(n_arms, 0.0));
    for (int b = 0; b < Bn; b++) {
        for (int k_arm = 0; k_arm < n_arms; k_arm++) {
            const double s = blocks[b].arm_scale
                             ? blocks[b].arm_scale(k_arm, k_grid) : 1.0;
            d_eff[b][k_arm] = s * blocks[b].d_fac_at(k_grid);
        }
    }
    std::vector<double>               basis_scratch;
    std::vector<std::pair<int,double>> multi_scratch;
    tulpa::compute_eta_joint_sparse_dispatch(
        x, etas, arms, parsed, blocks, k_grid, d_eff,
        basis_scratch, multi_scratch);

    // Analytic gradient: the production per-arm scatter for the requested
    // path, plus that path's block priors and the per-arm beta / RE priors.
    tulpa::DenseVec grad(n_x, 0.0);
    if (sparse) {
        tulpa::SparseHessianBuilder H;
        tulpa::build_joint_hessian_pattern(parsed, arms, blocks, n_x, H);
        std::vector<std::pair<int,double>>     active_scratch;
        std::vector<tulpa::DenseBasisActive>   active_db_scratch;
        std::vector<tulpa::DenseBasisScratch>  db_buffers(
            static_cast<std::size_t>(n_arms) * Bn);
        for (int k_arm = 0; k_arm < n_arms; k_arm++) {
            tulpa::scatter_arm_obs_joint_multi_sparse(
                x, etas[k_arm], parsed[k_arm], arms[k_arm],
                specs.views[k_arm], k_arm, blocks, k_grid, grad, H,
                active_scratch, basis_scratch, multi_scratch,
                active_db_scratch, db_buffers);
        }
        for (const auto& b : blocks) {
            if (b.add_prior_sparse) b.add_prior_sparse(H, grad, x, k_grid);
        }
        tulpa::add_per_arm_beta_re_priors_sparse(grad, H, x, parsed);
    } else {
        tulpa::DenseMat H(n_x, tulpa::DenseVec(n_x, 0.0));
        for (int k_arm = 0; k_arm < n_arms; k_arm++) {
            tulpa::scatter_arm_obs_joint_multi(
                x, etas[k_arm], parsed[k_arm], arms[k_arm],
                specs.views[k_arm], k_arm, blocks, k_grid, grad, H);
        }
        for (const auto& b : blocks) {
            if (b.add_prior) b.add_prior(grad, H, x, k_grid);
        }
        tulpa::add_per_arm_beta_re_priors(grad, H, x, parsed);
    }

    // Scalar objective: log_lik + the joint log-prior. log_prior_joint_blocks
    // carries every per-arm beta prior term add_per_arm_beta_re_priors writes
    // into the gradient (log_prior_per_arm_re): the consumer's per-coefficient
    // prior where it supplied one, DEFAULT_TAU_BETA otherwise. Any further beta
    // term here would put `logpost` and `grad` on different functions.
    double log_lik = tulpa::compute_total_log_lik_joint(specs.views, etas, 1);
    double logpost = log_lik +
                     tulpa::log_prior_joint_blocks(x, blocks, parsed, k_grid);

    Rcpp::NumericVector grad_out(n_x);
    for (int j = 0; j < n_x; j++) grad_out[j] = grad[j];

    return Rcpp::List::create(
        Rcpp::Named("logpost") = logpost,
        Rcpp::Named("grad")    = grad_out,
        Rcpp::Named("n_x")     = n_x
    );
}

// Outer-grid joint drivers (declared in nested_laplace_joint_multi.h).
Rcpp::List tulpa::run_multi_block_nested_laplace_joint(
    int                              n_grid,
    std::vector<JointArm>&           arms,
    const std::vector<ParsedArm>&    parsed,
    const std::vector<LatentBlock>&  blocks,
    int                              n_x_after_re,
    int                              max_iter,
    double                           tol,
    int                              n_threads,
    bool                             store_modes,
    const Rcpp::NumericVector&       x_init,
    bool                             store_Q,
    std::function<void(int)>         prep_at_grid,
    int                              n_threads_outer,
    const std::vector<int>&          tile_ids,
    const std::vector<int>&          tile_pilot_cells,
    double                           prune_tol,
    bool                             force_sparse,
    std::shared_ptr<CellCouplingSpec> cell_coupling_spec,
    JointPDMode                      pd_mode,
    StepCurvature                    step_curvature,
    int                              hessian_refresh,
    tulpa_progress::GridProgress*    progress,
    GridCheckpoint*                  checkpoint,
    const std::vector<double>&       x_init_per_cell,
    bool                             compute_skew,
    const std::vector<int>*          skew_probe_idx,
    const JointFixedBlockRequest*    fixed_block,
    const SubspaceDebiasOptions*     debias,
    const CilaOptions*               cila,
    // Factorization backend of the DENSE inner Newton: 0 auto, >0 CHOLMOD,
    // <0 dense. Orthogonal to force_sparse, which chooses between this driver
    // and the sparse-assembly one.
    int                              inner_sparse_override,
    int                              screen_iters,
    bool                             compute_eta_var,
    const ScreenOffset&              screen_log_offset,
    bool                             screen_only,
    bool                             mean_shift) {
    const int n_arms = static_cast<int>(arms.size());
    if (static_cast<int>(parsed.size()) != n_arms) {
        tulpa::stop("parsed and arms vectors must have the same length.");
    }

    // Cell-coupling setup. Resolve the spec's coupled-arm
    // set, validate it agrees with the per-arm `coupled` flags, and
    // invert each coupled arm's `cell_obs_map` into per-cell row lists
    // once for the whole fit.
    std::vector<int> coupled_arms;
    if (cell_coupling_spec) coupled_arms = cell_coupling_spec->arm_ids();
    const bool any_coupling = !coupled_arms.empty();

    std::vector<bool> arm_is_coupled(n_arms, false);
    for (int k : coupled_arms) {
        if (k < 0 || k >= n_arms) {
            tulpa::stop("cell_coupling: arm_ids() entry %d out of range "
                       "[0, %d).", {k, n_arms});
        }
        if (!arms[k].coupled) {
            tulpa::stop("cell_coupling: spec lists arm %d but the arm "
                       "has coupled = FALSE.", {k + 1});
        }
        arm_is_coupled[k] = true;
    }
    for (int k = 0; k < n_arms; k++) {
        if (arms[k].coupled && !arm_is_coupled[k]) {
            tulpa::stop("cell_coupling: arm %d has coupled = TRUE but the "
                       "registered spec's arm_ids() does not list it. "
                       "Register a spec whose arm_ids() includes this arm "
                       "(default \"separable\" does not couple any arm).",
                       {k + 1});
        }
    }

    std::vector<std::vector<std::vector<int>>> cell_rows;
    int n_cells = build_cell_rows_from_arms(arms, coupled_arms, cell_rows);

    int n_x = n_x_after_re;
    for (const auto& b : blocks) {
        n_x = std::max(n_x, b.start + b.size);
    }

    // Sparse-path detection. Triggered by (a) user opt-in via force_sparse,
    // (b) n_x crossing the dense-Newton threshold, or (c) a block that cannot
    // be scattered densely at all -- a non-INDEXED_SINGLE contribution, or a
    // prior with only a sparse scatter. blocks_require_sparse (latent_block.h)
    // owns that test so it stays a property of the block rather than something
    // each caller passes as force_sparse.
    bool needs_sparse = force_sparse || (n_x >= SPARSE_THRESHOLD) ||
                        blocks_require_sparse(blocks);
    if (needs_sparse) {
        // The sparse impl runs the outer grid across n_threads_outer with one
        // SparseHessianBuilder + Newton scratch + arm-spec set + scatter cache
        // per outer thread (the shared symbolic pattern is read-only across the
        // grid; only values + the CHOLMOD numeric factor are per-thread). The
        // thread count is clamped there by a memory budget on the replicated
        // builders, so a very wide field falls back to fewer outer threads.
        return run_multi_block_nested_laplace_joint_sparse_impl(
            n_grid, arms, parsed, blocks, n_x,
            max_iter, tol, n_threads,
            store_modes, x_init, store_Q,
            prep_at_grid, tile_ids, tile_pilot_cells, prune_tol,
            cell_coupling_spec, coupled_arms, cell_rows, n_cells, pd_mode,
            step_curvature, hessian_refresh, n_threads_outer, progress,
            checkpoint, x_init_per_cell,
            compute_skew, skew_probe_idx, fixed_block, debias, cila,
            screen_iters, compute_eta_var, screen_log_offset, screen_only,
            mean_shift
        );
    }

    // Per-outer-thread Newton scratch + CHOLMOD solver pool. The solver pool
    // lives inside run_nested_laplace_grid (one per outer thread); scratch
    // pool lives here because it's joint-shaped (per-arm etas).
    //
    // The dense joint path runs the outer grid SERIALLY.
    // Unlike the sparse path it does not replicate the arm specs / dispersion
    // per outer thread, so a parallel outer grid here would race on the shared
    // `specs` (sync_dispersion rewriting arm.phi) and on the coupled arms'
    // arm.phi read lock-free during the solve. Dense fits are small by
    // construction (n_x < SPARSE_THRESHOLD), so each cell solve is cheap and a
    // serial outer grid costs little; the inner per-observation eta reduction
    // still parallelises across n.threads.
    int n_outer = 1;
    // The fixed-effect block extraction needs its own
    // CHOLMOD context per outer slot; build it here, single-threaded, and only
    // when the driver was asked for a block.
    const bool want_fixed_block = fixed_block && fixed_block->active();
    const bool want_var_pass = compute_eta_var || mean_shift;
    std::vector<NewtonScratchJoint> scratch_pool(n_outer);
    for (auto& s : scratch_pool)
        s.allocate(n_x, arms, want_fixed_block || want_var_pass);
    // Hard linear constraints the blocks carry (hard_constraints.h), one state
    // per outer slot.
    std::vector<HardConstraintState> hard_pool(n_outer);
    for (auto& h : hard_pool) h.init(n_x, blocks);

    // Resolve each arm to a spec view ONCE for the whole grid: built-in family
    // arms materialize a builtin_family_spec + response, model-supplied arms
    // borrow their spec. sync_dispersion mutates this per cell (the phi-grid
    // axis), so it is NOT read-only; the dense path runs the outer grid serially
    // (n_outer = 1 above) so the single shared `specs` is touched by one thread
    // at a time. The scatter and the joint log-lik read every arm only through
    // these views.
    JointArmSpecs specs = build_joint_arm_specs(arms);

    // Inner-Laplace skewness diagnostic and mean shift: per-arm oracle built
    // once from the shared `specs`, valid only for the full solve (never the
    // cheap-pass screen, which reads a per-worker `cheap_specs_pool` entry
    // instead -- see is_cheap below). Coupled arms carry no per-obs oracle (it
    // would score the wrong, unused likelihood); they are scored by the cell
    // tensor contraction assigned per solve below whenever this fit
    // can carry one.
    const bool coupled_scored = any_coupling &&
        cell_curvature3_available(cell_coupling_spec.get(), coupled_arms, n_cells);
    JointCurvature3Oracles skew_curvature3_fns;
    if (compute_skew || mean_shift) {
        skew_curvature3_fns = build_joint_curvature3_fns(
            specs.views, any_coupling ? &arm_is_coupled : nullptr, coupled_scored);
    }

    // One cheap-pass specs view per outer worker slot. The cheap screen may run
    // per-tile chains concurrently; sync_dispersion mutates
    // the specs per cell (phi-grid axis), so each worker needs its own view to
    // avoid racing on the shared `specs`. Reserved for the cheap pass; the full
    // per-cell solve uses the shared read/synced `specs` on its own thread.
    const int n_cheap_workers = std::max(1, n_outer);
    std::vector<JointArmSpecs> cheap_specs_pool(n_cheap_workers);
    for (auto& cs : cheap_specs_pool) cs = build_joint_arm_specs(arms);

    // Inner-thread budget: single-thread when the outer grid saturates the
    // thread pool, but hand any surplus (grid smaller than the pool) to the
    // inner reduction via nested OpenMP so the long-pole cells are not solved
    // single-threaded while freed outer threads idle.
    int n_threads_inner_eff = joint_inner_thread_budget(n_outer, n_grid, n_threads);

    // Inner implementation: takes max_iter as a parameter so the cheap-pass
    // path can call this with max_iter=1 for a one-Newton-step screen at the
    // pilot mode. The 3-arg `solve_at_theta` wrapper below threads the outer
    // `max_iter` through.
    auto solve_at_theta_impl = [&](int k_grid,
                                   const std::vector<double>& prev_mode,
                                   SparseCholeskySolver* shared_solver,
                                   int max_iter_use,
                                   NewtonScratchJoint* scratch_override
                                   = nullptr,
                                   int cheap_worker = 0) -> LaplaceResult
    {
        const int n_inner = tulpa::nl_cell_solve_threads(n_threads, n_threads_inner_eff);
        // A cheap-screen call (scratch_override != nullptr) uses its worker's
        // private specs view; the full solve uses the shared `specs`.
        const bool is_cheap = (scratch_override != nullptr);
        if (is_cheap && (cheap_worker < 0 || cheap_worker >= n_cheap_workers))
            cheap_worker = 0;
        JointArmSpecs& specs_use =
            is_cheap ? cheap_specs_pool[cheap_worker] : specs;
        if (prep_at_grid) prep_at_grid(k_grid);
        for (const auto& b : blocks) {
            if (b.prep && !b.prep(k_grid)) {
                LaplaceResult bad;
                bad.mode = (static_cast<int>(prev_mode.size()) == n_x)
                           ? prev_mode
                           : std::vector<double>(n_x, 0.0);
                bad.log_marginal = -std::numeric_limits<double>::infinity();
                bad.n_iter = 0;
                bad.converged = false;
                bad.log_det_Q = 0.0;
                return bad;
            }
        }

        // prep_at_grid may have rewritten arm.phi (phi_grid axis); refresh the
        // built-in responses so the spec sees the current dispersion.
        specs_use.sync_dispersion(arms);

        // Cache per-block (k_arm, k_grid) -> d_eff. Per-block d_fac(k_grid)
        // is evaluated once; per-arm scaling is re-evaluated inside the
        // per-arm loops because compute_eta is called from inside the
        // Newton step many times.
        const int B = static_cast<int>(blocks.size());
        std::vector<double> d_fac_cache(B);
        for (int b = 0; b < B; b++) {
            d_fac_cache[b] = blocks[b].d_fac_at(k_grid);
        }

        auto compute_eta_joint = [&](const Rcpp::NumericVector& x,
                                     std::vector<Rcpp::NumericVector>& etas) {
            for (int k_arm = 0; k_arm < n_arms; k_arm++) {
                const ParsedArm& pa = parsed[k_arm];
                const int N_k    = arms[k_arm].N;
                const int p_k    = pa.p;
                const int n_re_k = pa.n_re_groups;
                const int bstart = pa.beta_start;
                const int rstart = pa.re_start;

                // Per-arm effective coefficients per block.
                std::vector<double> d_eff(B);
                for (int b = 0; b < B; b++) {
                    double s = blocks[b].arm_scale
                                ? blocks[b].arm_scale(k_arm, k_grid)
                                : 1.0;
                    d_eff[b] = s * d_fac_cache[b];
                }

                auto row_eta = [&](int i) -> double {
                    double e = (pa.offset.size() != 0) ? pa.offset[i] : 0.0;
                    for (int j = 0; j < p_k; j++) e += pa.X(i, j) * x[bstart + j];
                    if (n_re_k > 0) {
                        int g = static_cast<int>(pa.re_idx[i]) - 1;
                        if (g >= 0 && g < n_re_k) e += x[rstart + g];
                    }
                    for (int b = 0; b < B; b++) {
                        // field_coef = 0 arms (and rho = 0 BYM2 components,
                        // etc.) contribute nothing to eta; skip the index
                        // resolution entirely.
                        if (d_eff[b] == 0.0) continue;
                        int l = blocks[b].idx(i, k_arm);
                        if (l > 0 && l <= blocks[b].size) {
                            e += d_eff[b] * block_row_weight(blocks[b], i, k_arm)
                                          * x[blocks[b].start + l - 1];
                        }
                    }
                    return e;
                };
                // This assembly runs on every objective evaluation the line
                // search and the inner debiases make, so at one thread
                // tulpa_parallel_for takes a plain loop rather than entering
                // libgomp for a team of one. Each row
                // is independent, so the two routes compute the same numbers.
                tulpa_parallel_for(n_inner, N_k, [&](int i) {
                    etas[k_arm][i] = row_eta(i);
                });
            }
        };

        // `cm` is the coupled-cell curvature the Newton loop asks for: the
        // inner step's under `step_curvature` (joint_pd_step.h), the observed
        // Hessian on the final mode-pass for log_det_Q and the SEs.
        auto scatter_joint = [&](const Rcpp::NumericVector& x,
                                 const std::vector<Rcpp::NumericVector>& etas,
                                 DenseVec& grad, DenseMat& H, CurvatureMode cm) {
            for (int k_arm = 0; k_arm < n_arms; k_arm++) {
                // Cell-coupled arms route through the per-cell branch
                // below; skip their per-obs scatter.
                if (arm_is_coupled[k_arm]) continue;
                scatter_arm_obs_joint_multi(
                    x, etas[k_arm], parsed[k_arm], arms[k_arm],
                    specs_use.views[k_arm], k_arm,
                    blocks, k_grid, grad, H
                );
            }
            if (any_coupling) {
                scatter_cell_coupling_dense_branch(
                    *cell_coupling_spec, coupled_arms, cell_rows, n_cells,
                    arms, parsed, etas, blocks, k_grid, grad, H, cm
                );
            }
            for (const auto& b : blocks) {
                if (b.add_prior) b.add_prior(grad, H, x, k_grid);
            }
            add_per_arm_beta_re_priors(grad, H, x, parsed);
        };

        auto center_joint = [&](Rcpp::NumericVector& x) {
            center_joint_blocks(x, blocks, parsed, n_arms, k_grid,
                                [&](int b) { return d_fac_cache[b]; });
        };

        auto log_prior_joint = [&](const Rcpp::NumericVector& x,
                                    const std::vector<Rcpp::NumericVector>&)
            -> double {
            return log_prior_joint_blocks(x, blocks, parsed, k_grid);
        };

        int tid;
        #ifdef _OPENMP
        tid = omp_in_parallel() ? omp_get_thread_num() : 0;
        #else
        tid = 0;
        #endif

        NewtonScratchJoint& scratch = scratch_override
                                       ? *scratch_override
                                       : scratch_pool[tid];
        HardConstraintState& hard = hard_pool[tid];
        if (hard.active())
            hard.prior_conditioning =
                level_prior_conditioning(blocks, k_grid, scratch.x_try);

        JointSpecLogLik joint_ll{&specs_use.views, n_inner};
        if (any_coupling) {
            joint_ll.skip_arm = &arm_is_coupled;
            joint_ll.cell_coupling_log_lik_fn =
                [&](const std::vector<Rcpp::NumericVector>& e) {
                    return eval_cell_coupling_log_lik(
                        *cell_coupling_spec, coupled_arms, cell_rows, n_cells,
                        arms, e, /*phi_override=*/nullptr, n_inner
                    );
                };
        }
        // Cell tensor contraction for the coupled arms' gamma_3, rebuilt at the
        // dispersion this cell runs at. The dense outer grid is serial, so the
        // single shared oracle set is written by one thread at a time.
        if ((compute_skew || mean_shift) && !is_cheap && coupled_scored) {
            skew_curvature3_fns.cell_cubic = make_cell_cubic3(
                cell_coupling_spec.get(), coupled_arms, cell_rows, n_cells,
                arms, nullptr);
        }
        JointEtaVarRequest eta_var_req;
        if (want_var_pass && !is_cheap) {
            eta_var_req.keep_var = compute_eta_var;
            eta_var_req.shift_oracles = mean_shift ? &skew_curvature3_fns : nullptr;
            eta_var_req.keep_eta_shift = (n_arms == 1);
            eta_var_req.loadings = [&](const double* xm, RowLoadings& L) {
                std::vector<std::vector<double>> d_eff(
                    B, std::vector<double>(n_arms, 0.0));
                for (int b = 0; b < B; b++) {
                    for (int k_arm = 0; k_arm < n_arms; k_arm++) {
                        const double s = blocks[b].arm_scale
                                         ? blocks[b].arm_scale(k_arm, k_grid)
                                         : 1.0;
                        d_eff[b][k_arm] = s * d_fac_cache[b];
                    }
                }
                joint_row_loadings(xm, arms, parsed, blocks, k_grid, d_eff, L);
            };
        }
        return laplace_newton_solve_joint_ll(
            n_x,
            max_iter_use, tol,
            compute_eta_joint, scatter_joint, center_joint, log_prior_joint,
            joint_ll, scratch, prev_mode, shared_solver,
            store_Q, pd_mode,
            effective_step_curvature(step_curvature, any_coupling),
            compute_skew && !is_cheap, skew_probe_idx,
            (compute_skew && !is_cheap) ? &skew_curvature3_fns : nullptr,
            is_cheap ? nullptr : fixed_block,
            is_cheap ? nullptr : debias,
            is_cheap ? nullptr : cila,
            static_cast<std::uint64_t>(k_grid) + 1ULL,
            inner_sparse_override,
            eta_var_req.active() ? &eta_var_req : nullptr,
            hard.active() ? &hard : nullptr
        );
    };

    // 3-arg adapter for run_nested_laplace_grid (which calls
    // solve_at_theta(k, prev_mode, solver) without knowing about the
    // max_iter parameter). Threads the outer `max_iter` through.
    auto solve_at_theta = [&](int k_grid,
                              const std::vector<double>& prev_mode,
                              SparseCholeskySolver* shared_solver) -> LaplaceResult
    {
        LaplaceResult result = solve_at_theta_impl(k_grid, prev_mode, shared_solver,
                                                   max_iter, nullptr);
        if (store_modes) nl_retain_fitted_eta_single_arm(result, k_grid, arms, parsed, blocks);
        return result;
    };

    // Cheap-pass screening: a short inner Newton run warm-started from the
    // neighbour quasi-mode the driver chains across the lattice, returning
    // the quasi-mode and the Laplace log-marginal at it. The driver sweeps
    // cells in flat order and threads the previous screened cell's `.mode`
    // in as `warm`, so each cheap solve only corrects the residual drift
    // between adjacent lattice cells (much cheaper and far more
    // rank-faithful than a one-step screen from a single distant pilot).
    // The cheap pass runs after the pilot solve and before the full pass's
    // parallel fan-out, but is not itself serial: given tile metadata and more
    // than one outer thread, the driver chains the tile pilots serially and
    // then runs the per-tile chains concurrently. So these are one set per
    // outer worker slot -- CHOLMOD's cholmod_common is not thread-safe -- and
    // they stay separate from the fan-out's pool, whose entries are reserved
    // for the inner Newton on survivors.
    std::vector<SparseCholeskySolver> cheap_solvers(n_cheap_workers);
    std::vector<NewtonScratchJoint> cheap_scratches(n_cheap_workers);
    for (auto& cs : cheap_scratches) cs.allocate(n_x, arms);
    // The cheap screen only ranks cells; it never contributes a retained
    // block, so its scratches carry no extraction context.
    auto cheap_eval = [&](int k_grid,
                          const std::vector<double>& warm,
                          int n_steps, int worker) -> LaplaceResult {
        return solve_at_theta_impl(
            k_grid, warm, &cheap_solvers[worker], n_steps,
            &cheap_scratches[worker], /*cheap_worker=*/worker);
    };

    // Permit one nested OpenMP level for the grid solve only when the inner
    // reduction will use surplus threads; restored on return.
    NestedOmpLevels nested_levels(n_outer > 1 && n_threads_inner_eff > 1);
    const HessianPatternGuard pattern_guard;
    Rcpp::List out = run_nested_laplace_grid(
        n_grid, n_x, solve_at_theta, x_init, store_modes, n_outer,
        tile_ids, tile_pilot_cells,
        cheap_eval, prune_tol, progress, checkpoint, x_init_per_cell,
        nl_screen_iterations(blocks, screen_iters, max_iter),
        screen_log_offset,
        screen_only
    );
    pattern_guard.check("the joint nested-Laplace outer grid");
    return out;
}

Rcpp::List tulpa::run_multi_block_nested_laplace_joint_sparse_impl(
    int                              n_grid,
    std::vector<JointArm>&           arms,
    const std::vector<ParsedArm>&    parsed,
    const std::vector<LatentBlock>&  blocks,
    int                              n_x,
    int                              max_iter,
    double                           tol,
    int                              n_threads,
    bool                             store_modes,
    const Rcpp::NumericVector&       x_init,
    bool                             store_Q,
    std::function<void(int)>         prep_at_grid,
    const std::vector<int>&          tile_ids,
    const std::vector<int>&          tile_pilot_cells,
    double                           prune_tol,
    std::shared_ptr<CellCouplingSpec> cell_coupling_spec,
    const std::vector<int>&          coupled_arms,
    const std::vector<std::vector<std::vector<int>>>& cell_rows,
    int                              n_cells,
    JointPDMode                      pd_mode,
    StepCurvature                    step_curvature,
    int                              hessian_refresh,
    int                              n_threads_outer,
    tulpa_progress::GridProgress*    progress,
    GridCheckpoint*                  checkpoint,
    const std::vector<double>&       x_init_per_cell,
    bool                             compute_skew,
    const std::vector<int>*          skew_probe_idx,
    const JointFixedBlockRequest*    fixed_block,
    const SubspaceDebiasOptions*     debias,
    const CilaOptions*               cila,
    int                              screen_iters,
    bool                             compute_eta_var,
    const ScreenOffset&              screen_log_offset,
    bool                             screen_only,
    bool                             mean_shift
) {
    const int n_arms = static_cast<int>(arms.size());
    const int B      = static_cast<int>(blocks.size());

    const bool any_coupling = !coupled_arms.empty();
    std::vector<bool> arm_is_coupled(n_arms, false);
    for (int k : coupled_arms) {
        if (k >= 0 && k < n_arms) arm_is_coupled[k] = true;
    }

    // Outer-grid parallelism. Each full per-cell solve owns mutable state that
    // cannot be shared across concurrent cells -- the sparse Hessian builder,
    // the Newton scratch, the per-arm likelihood specs (whose built-in
    // dispersion the phi-grid axis rewrites per cell) and the DENSE_BASIS
    // scratch -- so each outer thread gets its own. The scatter index cache and
    // the coupled scatter plan are read-only offsets into the shared pattern,
    // so one of each serves every thread. The
    // cheap-screen sweep is not serial either -- it chains per-tile across the
    // same outer workers -- so it is worker-indexed the same way and SHARES
    // these pools slot for slot, the two phases being disjoint in time; only
    // its CHOLMOD solvers are separate. See the note at the `cheap_solvers`
    // declaration below. n_outer == 1 reproduces the prior serial path exactly
    // (one pool slot, used by every cell).
    //
    // The subspace sampler draws from R's RNG (rwmh.h), which is neither
    // reentrant nor schedule-independent, so a debiased grid is integrated
    // serially whatever the caller asked for.
    if (debias && (!debias->idx.empty() || debias->exact)) n_threads_outer = 1;
    int n_outer = std::max(1, n_threads_outer);

    // Build the joint Hessian sparsity pattern + scatter index cache ONCE into
    // slot 0, size a memory guard from its nnz, clamp the outer width, then
    // REPLICATE slot 0 across every remaining full-solve and cheap-pass slot by
    // copy. The pattern enumeration + dedup is the dominant pre-grid cost at EVA
    // scale, all of it serial, so building it once per outer thread and once per
    // cheap worker would put minutes of single-threaded work in front of a wide
    // coupled field (e.g. occu_cover's 3-arm cell-coupled fields) before the
    // parallel grid started.
    // The pattern is fit-level invariant; a builder copy shares the read-only
    // entry_map (shared_ptr, O(1)) and deep-copies only the per-thread CSC
    // arrays + the mutable `values`, so the copies cost a memcpy rather than a
    // re-enumeration. The scatter cache's and the coupled plan's flat slots are
    // identical across builders sharing the pattern, and both are keyed on the
    // pattern rather than on a builder, so each is built once and shared.
    std::vector<SparseHessianBuilder> H_builders(1);
    if (progress) progress->note("preparing joint Hessian sparsity pattern");
    { TULPA_PROFILE_PHASE(PHASE_PATTERN_BUILD);
      build_joint_hessian_pattern(parsed, arms, blocks, n_x, H_builders[0],
                                  coupled_arms, cell_rows, n_cells); }
    {
        const size_t nnz = H_builders[0].values.size();
        // Per-thread working set: each builder's own row_idx(int) +
        // values(double) CSC arrays, plus the CHOLMOD factor each concurrent
        // solve carries. The entry_map (~48 B per nonzero) is stored ONCE and
        // shared across every builder, so it does not scale with the thread
        // count.
        const size_t per_builder = nnz * (sizeof(int) + sizeof(double));
        // Measure the factor the inner solve will actually allocate rather than
        // guessing its fill-in: a one-time supernodal symbolic analyze of the
        // joint Hessian pattern (the same as_cholmod view + supernodal
        // cholmod_common the solve uses) yields the true L->x size. 2D-mesh
        // Cholesky fill-in is superlinear (nnz(L) grows faster than nnz(Q)), so
        // a flat multiple of nnz(Q) under-counts a fine SPDE field and lets the
        // clamp over-provision outer threads. The analyze is symbolic (no
        // numeric values needed) and runs once in serial setup. Falls back to a
        // 2x-nnz estimate only if the analyze produces no factor.
        size_t per_factor;
        {
            SparseCholeskySolver sizing_solver;
            cholmod_sparse Hv = H_builders[0].as_cholmod(&sizing_solver.common());
            sizing_solver.analyze(&Hv);
            per_factor = sizing_solver.analyzed_factor_bytes();
            if (per_factor == 0) per_factor = nnz * 2 * sizeof(double);
        }
        // Per-thread Newton scratch is O(n_x): x / x_try / grad / delta (the
        // per-arm eta buffers are O(sum N_k), bounded by the data). Small next
        // to the factor for a wide field; counted conservatively so the estimate
        // rounds up rather than down.
        const size_t per_scratch = static_cast<size_t>(n_x) * 4 * sizeof(double);
        const size_t per_thread  = per_builder + per_factor + per_scratch + 1;
        // Budget the replicated per-thread working set against the memory that
        // is actually FREE, not installed: budgeting against total
        // over-provisions on a loaded box -- 50% of a 64 GB machine is 32
        // GB even when only 40 GB is free and 23 GB is already committed, so the
        // grid still spilled into swap / OOM. A safety fraction of free RAM
        // goes to the per-thread pool; the remainder is left for the grid
        // results accumulating during the solve, CHOLMOD fill-in beyond the 2x
        // nnz factor estimate, and OS headroom. Fall back to half of total, then
        // a fixed 2 GB, when the queries are unavailable.
        //
        // Both readings are taken ONCE per session. A live reading makes the
        // resolved outer width -- and through it the warm-start route, the
        // uncoupled arms' inner reduction width, and the last bits of every
        // reported number -- a function of what else the machine happened to
        // be doing at the moment of the call, so the same model fitted twice
        // in one session could
        // disagree. The model-dependent term (`per_thread`) is still computed
        // per call, so a larger model is still clamped harder; only the
        // machine-state term is frozen.
        static const size_t avail = tulpa::available_ram_bytes();
        static const size_t total = tulpa::total_ram_bytes();
        const size_t budget = tulpa::outer_thread_mem_budget(avail, total);
        const int requested_outer = n_outer;
        const int max_builders = tulpa::outer_thread_cap(budget, per_thread);
        if (n_outer > max_builders) n_outer = max_builders;

        // Surface the clamp so "do the best it can" is visible rather than a
        // silent slowdown (or, in the floor case, an impending OOM). This runs
        // in serial setup on the main R thread -- before any parallel region --
        // so an R warning here is safe.
        const double gb = 1024.0 * 1024.0 * 1024.0;
        if (per_thread > budget) {
            // Even a single outer thread's working set does not fit the budget:
            // proceed best-effort at one thread, but it may swap. Point at the
            // real remedies (coarser grid, checkpoint/resume).
            char msg[512];
            std::snprintf(msg, sizeof(msg),
                "tulpa: this joint fit's per-cell working set is about %.1f GB, "
                "larger than the memory budget (%.1f GB of %.1f GB free). Running "
                "single-threaded and best-effort; the fit may page to disk or run "
                "out of memory. Consider a coarser grid/resolution, freeing RAM, "
                "or control$checkpoint to make the run resumable.",
                static_cast<double>(per_thread) / gb,
                static_cast<double>(budget) / gb,
                static_cast<double>(avail) / gb);
            Rcpp::warning(std::string(msg));
        } else if (n_outer < requested_outer) {
            char msg[512];
            std::snprintf(msg, sizeof(msg),
                "tulpa: reduced outer grid threads from %d to %d to fit the "
                "memory budget (%.1f GB of %.1f GB free, ~%.2f GB per thread). "
                "The fit runs fewer concurrent grid cells and takes longer; free "
                "RAM or lower n_threads_outer to avoid the reduction.",
                requested_outer, n_outer,
                static_cast<double>(budget) / gb,
                static_cast<double>(avail) / gb,
                static_cast<double>(per_thread) / gb);
            Rcpp::warning(std::string(msg));
        }
    }

    // n_outer is now the realised outer width (after the memory clamp); it is
    // forwarded to run_nested_laplace_grid, which stamps it on the reporter for
    // the parallel-grid ETA and the "| N threads" console suffix. Resize
    // BEFORE building the slot-0 cache so &H_builders[0] is its
    // final address when the cache (validity-keyed on the builder pointer) and
    // the copies bind to it.
    H_builders.resize(n_outer);

    // Scatter index cache for the uncoupled arms and flat-offset plan for the
    // coupled ones, resolved once against slot 0's pattern and read by every
    // builder that shares it.
    ScatterIndexCache  idx_cache;
    CoupledScatterPlan coupled_plan;
    { TULPA_PROFILE_PHASE(PHASE_PATTERN_BUILD);
      build_scatter_index_cache(parsed, arms, blocks, H_builders[0], idx_cache,
                                &arm_is_coupled);
      if (any_coupling) {
          build_coupled_scatter_plan(parsed, arms, blocks, coupled_arms,
                                     cell_rows, n_cells, n_x, H_builders[0],
                                     coupled_plan);
      }
      for (int t = 1; t < n_outer; t++) {
          H_builders[t] = H_builders[0];     // shares the read-only pattern
      } }

    const bool want_fixed_block = fixed_block && fixed_block->active();
    std::vector<NewtonScratchJointSparse> scratches(n_outer);
    for (auto& s : scratches)
        s.allocate(n_x, arms, want_fixed_block || compute_eta_var || mean_shift);

    // Hard linear constraints the blocks carry (hard_constraints.h), one state
    // per outer slot: the pinned copy of the Hessian and its factor are
    // per-solve working storage.
    std::vector<HardConstraintState> hard_pool(n_outer);
    for (auto& h : hard_pool) h.init(n_x, blocks);
    const bool any_hard = !hard_pool.empty() && hard_pool[0].active();

    // Per-thread arm specs, built in place: JointArmSpecs is self-referential
    // (its views point at the owner's own storage and members), so it cannot be
    // moved into a pool slot -- see build_joint_arm_specs_into. Read-only in
    // structure; only the built-in dispersion is rewritten per cell, into the
    // owning thread's copy under a short critical (see below).
    std::vector<JointArmSpecs> specs_pool(n_outer);
    for (auto& sp : specs_pool) build_joint_arm_specs_into(arms, sp);

    // Inner-Laplace skewness diagnostic: one per-arm oracle vector per outer
    // slot (mirrors specs_pool / db_buffers_pool -- each JointArmSpecs is
    // self-referential, so its curvature3 closures must be built from ITS OWN
    // views, not a shared copy). Coupled arms carry no per-obs oracle; the cell
    // tensor contraction assigned into the owning slot per solve scores them.
    const bool coupled_scored = any_coupling &&
        cell_curvature3_available(cell_coupling_spec.get(), coupled_arms, n_cells);
    std::vector<JointCurvature3Oracles> skew_curvature3_fns_pool;
    if (compute_skew || mean_shift) {
        skew_curvature3_fns_pool.resize(n_outer);
        for (int t = 0; t < n_outer; t++) {
            skew_curvature3_fns_pool[t] = build_joint_curvature3_fns(
                specs_pool[t].views, any_coupling ? &arm_is_coupled : nullptr,
                coupled_scored);
        }
    }

    std::vector<std::vector<DenseBasisScratch>> db_buffers_pool(n_outer);
    for (auto& d : db_buffers_pool)
        d.resize(static_cast<size_t>(n_arms) * B);

    // Latent-factor blocks: their scores are integrated out per unit by the
    // fixed-point solve of latent_factor_marginal.h, which reads the third
    // derivative of every arm a factor reaches. One oracle set per outer slot,
    // built from that slot's own spec views.
    const std::vector<int> factor_blocks = factor_block_indices(blocks);
    const std::vector<int> factor_coords = factor_curvature_coords(parsed, blocks);
    std::vector<std::vector<Curvature3Oracle>> factor_l3_pool;
    std::vector<Rcpp::NumericVector> tilt_x_pool, curv_x_pool;
    std::vector<std::vector<Rcpp::NumericVector>> tilt_eta_pool, curv_eta_pool;
    if (!factor_blocks.empty()) {
        tilt_eta_pool.resize(n_outer);
        for (auto& etas : tilt_eta_pool) {
            tilt_x_pool.emplace_back(n_x);
            for (const auto& arm : arms) etas.emplace_back(arm.N);
        }
        curv_eta_pool.resize(n_outer);
        for (auto& etas : curv_eta_pool) {
            curv_x_pool.emplace_back(n_x);
            for (const auto& arm : arms) etas.emplace_back(arm.N);
        }
        factor_l3_pool.resize(n_outer);
        for (int t = 0; t < n_outer; t++) {
            factor_l3_pool[t].resize(n_arms);
            for (int k = 0; k < n_arms; k++) {
                if (arm_is_coupled[k]) continue;
                const ArmSpecView& v = specs_pool[t].views[k];
                factor_l3_pool[t][k] = build_spec_curvature3_oracle(
                    *v.spec, v.response_data, *v.data, *v.layout, *v.params);
            }
        }
        for (int k = 0; k < n_arms; k++) {
            bool reached = false;
            for (int b : factor_blocks)
                if (k >= blocks[b].factor_first_arm) reached = true;
            if (!reached) continue;
            if (arm_is_coupled[k]) {
                tulpa::stop("Arm %d is cell-coupled and reads a latent-factor "
                           "block; latent factors enter per-observation arms "
                           "only.", {k + 1});
            }
            if (!factor_l3_pool[0][k].scalar) {
                tulpa::stop("Arm %d reads a latent-factor block, whose scores "
                           "are integrated by a Laplace approximation that "
                           "needs the third derivative of the arm's "
                           "log-likelihood in its linear predictor; the arm's "
                           "likelihood provides none (%s).", {k + 1,
                           factor_l3_pool[0][k].declined.empty()
                               ? "multi-process likelihood"
                               : factor_l3_pool[0][k].declined.c_str()});
            }
        }
    }

    // Cheap-pass solver, one per outer worker slot. The cheap screen may run
    // per-tile chains concurrently and CHOLMOD's
    // cholmod_common is not thread-safe, so each worker needs its own factor.
    // The remaining per-worker state -- builder, scatter cache, Newton scratch,
    // arm specs, dense-basis buffers -- is SHARED with the full per-thread pool
    // above: the cheap screen and the full inner Newton are strictly disjoint in
    // time (run_nested_laplace_grid softmax-prunes over the whole grid before
    // any full solve), so worker `w` and thread `w` never touch slot `w` at
    // once. Sharing halves the pre-grid working set -- the nnz-scaled builder +
    // scatter cache dominate it -- at a fixed outer width, so a requested
    // n_outer costs one replicated pool, not two (setup peak).
    const int n_cheap_workers = std::max(1, n_outer);
    std::vector<SparseCholeskySolver> cheap_solvers(n_cheap_workers);

    // Inner-thread budget: surplus outer threads (grid smaller than the pool)
    // are handed to the inner reduction via nested OpenMP; the split stays
    // within the outer budget so it never oversubscribes.
    const int n_threads_inner_eff = joint_inner_thread_budget(n_outer, n_grid, n_threads);

    auto solve_at_theta_impl = [&](int k_grid,
                                   const std::vector<double>& prev_mode,
                                   SparseCholeskySolver* shared_solver,
                                   int max_iter_use,
                                   bool use_cheap_scratch,
                                   int cheap_worker = 0) -> LaplaceResult
    {
        const int n_inner = tulpa::nl_cell_solve_threads(n_threads, n_threads_inner_eff);
        // Pick this outer thread's resource slot. The cheap-screen sweep uses
        // the cheap_* pool indexed by its worker slot (serial -> 0, per-tile
        // parallel -> omp thread id); the full solve uses the per-thread pool
        // indexed by the OpenMP thread id.
        int tid = 0;
        #ifdef _OPENMP
        if (!use_cheap_scratch) tid = omp_get_thread_num();
        #endif
        if (tid < 0 || tid >= n_outer) tid = 0;
        if (cheap_worker < 0 || cheap_worker >= n_cheap_workers) cheap_worker = 0;
        // Cheap screen and full solve are disjoint in time, so both index the
        // single shared per-worker pool by this slot (cheap: worker id; full:
        // omp thread id), each in [0, n_outer).
        const int slot = use_cheap_scratch ? cheap_worker : tid;
        JointArmSpecs& specs_use = specs_pool[slot];

        // phi-grid axis: prep_at_grid rewrites the SHARED `arms` dispersion for
        // this cell, then sync copies it into THIS thread's specs. Both run
        // under one short critical so a concurrent cell's prep cannot clobber
        // the dispersion between our write and our snapshot; the expensive
        // Newton solve below then runs lock-free on the thread-local specs.
        // (prep_at_grid touches only arm.phi; the spatial block prep below is
        // independent of it and stays outside the critical, as in the dense
        // parallel driver.)
        // Per-thread snapshot of the coupled arms' dispersion, taken under the
        // SAME critical that rewrites it. The non-coupled arms read their
        // dispersion from the thread-local `specs_use` (synced just below); the
        // coupled cell-coupling path has no spec view, so without this snapshot
        // it would read the shared `arms[k].phi` lock-free during the Newton
        // solve while a concurrent cell's prep_at_grid rewrites it -- the
        // gridded beta precision (`phi.grid.pos`) race behind.
        std::vector<double> coupled_phi(coupled_arms.size(), 0.0);
        {
            TULPA_PROFILE_PHASE(PHASE_PREP);
            #ifdef _OPENMP
            #pragma omp critical(nl_sparse_phi)
            #endif
            {
                if (prep_at_grid) prep_at_grid(k_grid);
                specs_use.sync_dispersion(arms);
                for (std::size_t kk = 0; kk < coupled_arms.size(); ++kk)
                    coupled_phi[kk] = arms[coupled_arms[kk]].phi;
            }
        }
        const double* coupled_phi_ptr =
            coupled_arms.empty() ? nullptr : coupled_phi.data();

        for (const auto& b : blocks) {
            TULPA_PROFILE_PHASE(PHASE_PREP);
            if (b.prep && !b.prep(k_grid)) {
                LaplaceResult bad;
                bad.mode = (static_cast<int>(prev_mode.size()) == n_x)
                           ? prev_mode
                           : std::vector<double>(n_x, 0.0);
                bad.log_marginal = -std::numeric_limits<double>::infinity();
                bad.n_iter = 0;
                bad.converged = false;
                bad.log_det_Q = 0.0;
                return bad;
            }
        }

        // Per-block-per-arm d_eff cache: d_fac(k_grid) * arm_scale(k_arm, k_grid).
        std::vector<std::vector<double>> d_eff(B, std::vector<double>(n_arms, 0.0));
        for (int b = 0; b < B; b++) {
            double dfac = blocks[b].d_fac_at(k_grid);
            for (int k_arm = 0; k_arm < n_arms; k_arm++) {
                double s = blocks[b].arm_scale
                            ? blocks[b].arm_scale(k_arm, k_grid)
                            : 1.0;
                d_eff[b][k_arm] = s * dfac;
            }
        }

        // Per-call scratch for the inner scatter / eta dispatch.
        std::vector<double>              basis_scratch;
        std::vector<std::pair<int,double>> active_scratch;
        std::vector<std::pair<int,double>> multi_scratch;
        std::vector<DenseBasisActive>     active_db_scratch;
        // db_buffers is a reference into the lifted-out per-thread storage so
        // each (k_arm, b) cache survives across the outer-grid cells this
        // thread solves.
        std::vector<DenseBasisScratch>&   db_buffers = db_buffers_pool[slot];

        auto compute_eta_joint = [&](const Rcpp::NumericVector& x,
                                     std::vector<Rcpp::NumericVector>& etas) {
            compute_eta_joint_sparse_dispatch(
                x, etas, arms, parsed, blocks, k_grid,
                d_eff, basis_scratch, multi_scratch);
        };

        SparseHessianBuilder& H_use = H_builders[slot];
        const ScatterIndexCache* idx_cache_use = &idx_cache;

        // Linear tilt of the inner objective carrying the latent-factor score
        // marginalisation (latent_factor_marginal.h); empty without factors.
        std::vector<double> factor_tilt(factor_blocks.empty() ? 0 : n_x, 0.0);
        FactorProx factor_prox;
        // The full solve also carries the curvature of the scores' log-determinant
        // (factor_score_marginal_curvature) on the observed Hessian.
        bool factor_curv_on = false;
        std::function<bool(const std::vector<double>&, std::vector<double>&)> factor_tilt_at;
        std::vector<double> factor_D;

        // `cm` is the coupled-cell curvature the Newton loop asks for: the
        // inner step's under `step_curvature` (joint_pd_step.h), the observed
        // Hessian on the final mode-pass so log_det_Q and the SEs are the true
        // curvature at the mode.
        auto scatter_joint_sparse = [&](const Rcpp::NumericVector& x,
                                         const std::vector<Rcpp::NumericVector>& etas,
                                         DenseVec& grad,
                                         SparseHessianBuilder& H,
                                         CurvatureMode cm,
                                         bool grad_only) {
            for (int k_arm = 0; k_arm < n_arms; k_arm++) {
                if (arm_is_coupled[k_arm]) continue;
                scatter_arm_obs_joint_multi_sparse(
                    x, etas[k_arm], parsed[k_arm], arms[k_arm],
                    specs_use.views[k_arm], k_arm,
                    blocks, k_grid, grad, H,
                    active_scratch, basis_scratch, multi_scratch,
                    active_db_scratch, db_buffers,
                    idx_cache_use, n_inner
                );
            }
            if (any_coupling) {
                // A grad-only step reuses a cached factor, so the coupled-cell
                // spec may skip its Hessian (digamma/trigamma) work; the
                // curvature mode is irrelevant on such a step. The chunks run
                // as tasks inside the outer grid (idle grid threads take them)
                // and on a team of n_inner outside it (the serial pilot and
                // screen, which have the whole pool).
                scatter_cell_coupling_sparse_branch(
                    *cell_coupling_spec, coupled_arms, cell_rows, n_cells,
                    arms, parsed, etas, blocks, k_grid, grad, H, coupled_plan,
                    cm, grad_only, coupled_phi_ptr, n_inner
                );
            }
            for (const auto& b : blocks) {
                if (b.add_prior_sparse) b.add_prior_sparse(H, grad, x, k_grid);
            }
            add_per_arm_beta_re_priors_sparse(grad, H, x, parsed);
            if (!factor_blocks.empty()) {
                for (int j = 0; j < n_x; j++) grad[j] += factor_tilt[j];
                if (factor_prox.active())
                    factor_prox.add_grad_hess(x, grad, H, grad_only);
                if (!grad_only && cm == CurvatureMode::Observed) {
                    add_factor_observed_cross(x, etas, arms, specs_use.views,
                                              blocks, factor_blocks, d_eff,
                                              arm_is_coupled, H);
                    if (factor_curv_on && factor_score_marginal_curvature(
                            x, etas, arms, parsed, specs_use.views, blocks,
                            factor_blocks, d_eff, arm_is_coupled, factor_coords,
                            factor_tilt_at, factor_D)) {
                        const int nc = static_cast<int>(factor_coords.size());
                        for (int a = 0; a < nc; a++)
                            for (int b = 0; b <= a; b++)
                                H.add(factor_coords[a], factor_coords[b],
                                      -factor_D[static_cast<std::size_t>(a) * nc + b]);
                    }
                }
            }
        };

        auto center_joint = [&](Rcpp::NumericVector& x) {
            center_joint_blocks(
                x, blocks, parsed, n_arms, k_grid,
                [&](int b) { return blocks[b].d_fac_at(k_grid); });
        };

        auto log_prior_joint = [&](const Rcpp::NumericVector& x,
                                    const std::vector<Rcpp::NumericVector>&)
            -> double {
            double lp = log_prior_joint_blocks(x, blocks, parsed, k_grid);
            for (std::size_t j = 0; j < factor_tilt.size(); j++)
                lp += factor_tilt[j] * x[j];
            if (factor_prox.active()) lp += factor_prox.log_density(x);
            return lp;
        };

        NewtonScratchJointSparse& sc = scratches[slot];
        JointSpecLogLik joint_ll{&specs_use.views, n_inner};
        if (any_coupling) {
            joint_ll.skip_arm = &arm_is_coupled;
            joint_ll.cell_coupling_log_lik_fn =
                [&](const std::vector<Rcpp::NumericVector>& e) {
                    return eval_cell_coupling_log_lik(
                        *cell_coupling_spec, coupled_arms, cell_rows, n_cells,
                        arms, e, coupled_phi_ptr, n_inner
                    );
                };
        }
        // The cheap-screen pass always re-factorizes (refresh = 1) so the
        // pruning ranking stays faithful to a full Newton screen; factor reuse
        // applies only to the full per-cell solve.
        const int refresh_use = use_cheap_scratch ? 1 : hessian_refresh;
        const bool want_skew = compute_skew && !use_cheap_scratch;
        const bool want_shift = mean_shift && !use_cheap_scratch;
        // Cell tensor contraction for the coupled arms' gamma_3, rebuilt at the
        // dispersion snapshot this cell runs at, into the slot this thread owns.
        if ((want_skew || want_shift) && coupled_scored) {
            skew_curvature3_fns_pool[slot].cell_cubic = make_cell_cubic3(
                cell_coupling_spec.get(), coupled_arms, cell_rows, n_cells,
                arms, coupled_phi_ptr);
        }
        JointEtaVarRequest eta_var_req;
        if ((compute_eta_var || want_shift) && !use_cheap_scratch) {
            eta_var_req.keep_var = compute_eta_var;
            eta_var_req.shift_oracles =
                want_shift ? &skew_curvature3_fns_pool[slot] : nullptr;
            eta_var_req.keep_eta_shift = (n_arms == 1);
            eta_var_req.loadings = [&](const double* xm, RowLoadings& L) {
                joint_row_loadings(xm, arms, parsed, blocks, k_grid, d_eff, L);
            };
        }
        // `full = false` is a bare mode-find: the read-outs of the final mode
        // (stored precision, skewness probe, fixed-effect block, debiases,
        // predictor variances) are left to the solve that returns.
        if (any_hard)
            hard_pool[slot].prior_conditioning =
                level_prior_conditioning(blocks, k_grid, sc.x_try);
        auto solve_once = [&](const std::vector<double>& warm, bool full) {
            factor_curv_on = full && !factor_blocks.empty();
            const bool skew_now = want_skew && full;
            const bool extras   = full && !use_cheap_scratch;
            return laplace_newton_solve_joint_sparse_ll(
                n_x,
                max_iter_use, tol,
                compute_eta_joint, scatter_joint_sparse,
                center_joint, log_prior_joint,
                joint_ll, H_use, sc, warm, shared_solver, store_Q && full,
                pd_mode,
                effective_step_curvature(step_curvature, any_coupling),
                refresh_use,
                skew_now, skew_probe_idx,
                skew_now ? &skew_curvature3_fns_pool[slot] : nullptr,
                extras ? fixed_block : nullptr,
                extras ? debias : nullptr,
                extras ? cila : nullptr,
                static_cast<std::uint64_t>(k_grid) + 1ULL,
                (full && eta_var_req.active()) ? &eta_var_req : nullptr,
                any_hard ? &hard_pool[slot] : nullptr
            );
        };
        if (factor_blocks.empty()) return solve_once(prev_mode, true);

        factor_tilt_at = [&](const std::vector<double>& xs,
                             std::vector<double>& out) -> bool {
            auto& xv = tilt_x_pool[slot];
            auto& tilt_etas = tilt_eta_pool[slot];
            std::copy(xs.begin(), xs.end(), xv.begin());
            compute_eta_joint(xv, tilt_etas);
            return factor_score_marginal_tilt(
                xv, tilt_etas, arms, parsed, specs_use.views,
                factor_l3_pool[slot], blocks, factor_blocks, d_eff,
                arm_is_coupled, k_grid, out);
        };
        // The curvature of the score log-determinant at a round's centre,
        // evaluated on its own buffers: factor_score_marginal_curvature calls
        // factor_tilt_at, which overwrites the tilt buffers.
        auto factor_curv_at = [&](const std::vector<double>& xs,
                                  std::vector<double>& D) -> bool {
            auto& xv = curv_x_pool[slot];
            auto& etas = curv_eta_pool[slot];
            std::copy(xs.begin(), xs.end(), xv.begin());
            compute_eta_joint(xv, etas);
            return factor_score_marginal_curvature(
                xv, etas, arms, parsed, specs_use.views, blocks,
                factor_blocks, d_eff, arm_is_coupled, factor_coords,
                factor_tilt_at, D);
        };
        // The score-marginal objective g = f - 1/2 sum_l log det H_l at a
        // point whose scores are at their conditional modes (a round's mode),
        // on the curvature buffers.
        auto factor_objective_at = [&](const std::vector<double>& xs,
                                       double& g) -> bool {
            auto& xv = curv_x_pool[slot];
            auto& etas = curv_eta_pool[slot];
            std::copy(xs.begin(), xs.end(), xv.begin());
            compute_eta_joint(xv, etas);
            FactorUnitState st;
            if (!factor_unit_state(xv, etas, arms, specs_use.views, nullptr,
                                   blocks, factor_blocks, d_eff,
                                   arm_is_coupled, st)) return false;
            g = joint_ll(etas) + log_prior_joint_blocks(xv, blocks, parsed, k_grid)
                - 0.5 * st.log_det;
            return std::isfinite(g);
        };
        factor_prox.coords = factor_coords;
        return solve_factor_score_marginal(
            solve_once, factor_tilt_at, factor_curv_at, factor_objective_at,
            factor_tilt, factor_prox, prev_mode, n_x, blocks,
            factor_blocks, tol, kFactorMarginalMaxRounds);
    };

    auto solve_at_theta = [&](int k_grid,
                              const std::vector<double>& prev_mode,
                              SparseCholeskySolver* shared_solver) -> LaplaceResult
    {
        LaplaceResult result = solve_at_theta_impl(k_grid, prev_mode, shared_solver,
                                                   max_iter, /*use_cheap_scratch=*/false);
        if (store_modes) nl_retain_fitted_eta_single_arm(result, k_grid, arms, parsed, blocks);
        return result;
    };

    auto cheap_eval = [&](int k_grid,
                          const std::vector<double>& warm,
                          int n_steps, int worker) -> LaplaceResult {
        return solve_at_theta_impl(
            k_grid, warm, &cheap_solvers[worker],
            n_steps, /*use_cheap_scratch=*/true, /*cheap_worker=*/worker);
    };

    // Permit one nested OpenMP level for the grid solve only when the inner
    // reduction will use surplus threads; restored on return.
    NestedOmpLevels nested_levels(n_outer > 1 && n_threads_inner_eff > 1);
    const HessianPatternGuard pattern_guard;
    Rcpp::List out = run_nested_laplace_grid(
        n_grid, n_x, solve_at_theta, x_init, store_modes,
        /*n_outer=*/n_outer,
        tile_ids, tile_pilot_cells,
        cheap_eval, prune_tol, progress, checkpoint, x_init_per_cell,
        nl_screen_iterations(blocks, screen_iters, max_iter),
        screen_log_offset,
        screen_only
    );
    pattern_guard.check("the sparse joint nested-Laplace outer grid");
    // Report the outer width the solve actually ran at. It is what the memory
    // clamp above resolved to, not what the caller asked for, and it sets the
    // warm-start route (one chained pass, or a pilot fanned out) and the
    // uncoupled arms' inner reduction width -- so when two fits of one model
    // report different widths, that is the explanation for a change in their
    // last bits. The coupled-cell partition does not depend on it.
    out["n_outer"] = n_outer;
    return out;
}

namespace tulpa {

template<class Vector>
inline double joint_row_eta_value(
    const Vector& x, const ParsedArm& pa, int arm, int row,
    const std::vector<LatentBlock>& blocks, int cell,
    const std::vector<std::vector<double>>& d_eff,
    std::vector<double>& basis_scratch,
    std::vector<std::pair<int, double>>& multi_scratch,
    const std::vector<std::vector<double>>* dense_fields = nullptr
) {
    double e = pa.offset.size() ? pa.offset[row] : 0.0;
    if (dense_fields) for (std::size_t b = 0; b < blocks.size(); ++b) {
        if (blocks[b].contrib_kind == BlockContribKind::DENSE_BASIS)
            e += d_eff[b][arm] * block_row_weight(blocks[b], row, arm) * (*dense_fields)[b][row];
    }
    visit_joint_arm_row(pa, arm, row, blocks, cell, d_eff, basis_scratch,
        multi_scratch,
        [&](int col, double c) { e += c * x[col]; },
        [&](int u, int l, double c) { e += c * x[u] * x[l]; }, dense_fields != nullptr);
    return e;
}
void compute_eta_joint_sparse_dispatch(
    const Rcpp::NumericVector&        x,
    std::vector<Rcpp::NumericVector>& etas,
    const std::vector<JointArm>&      arms,
    const std::vector<ParsedArm>&     parsed,
    const std::vector<LatentBlock>&   blocks,
    int                                k_grid,
    const std::vector<std::vector<double>>& d_eff,
    std::vector<double>&              basis_scratch,
    std::vector<std::pair<int,double>>& multi_scratch
) {
    const int n_arms = static_cast<int>(arms.size());
    for (int k_arm = 0; k_arm < n_arms; k_arm++) {
        const ParsedArm& pa = parsed[k_arm];
        const int N_k = arms[k_arm].N;
        std::vector<std::vector<double>> dense_fields(blocks.size());
        for (std::size_t b = 0; b < blocks.size(); ++b) {
            if (blocks[b].contrib_kind == BlockContribKind::DENSE_BASIS)
                dense_basis_field(blocks[b], N_k, k_arm, k_grid, x.begin() + blocks[b].start, dense_fields[b]);
        }
        for (int i = 0; i < N_k; i++) {
            etas[k_arm][i] = joint_row_eta_value(x, pa, k_arm, i, blocks,
                k_grid, d_eff, basis_scratch, multi_scratch, &dense_fields);
        }
    }
}

void nl_retain_fitted_eta_single_arm(
    LaplaceResult& result, int cell,
    const std::vector<JointArm>& arms,
    const std::vector<ParsedArm>& parsed,
    const std::vector<LatentBlock>& blocks
) {
    if (arms.size() != 1 || !std::isfinite(result.log_marginal)) return;
    TULPA_PROFILE_PHASE(PHASE_ETA);
    const int N = arms[0].N;
    std::vector<std::vector<double>> d_eff(blocks.size(), std::vector<double>(1));
    for (std::size_t b = 0; b < blocks.size(); ++b) {
        const double s = blocks[b].arm_scale ? blocks[b].arm_scale(0, cell) : 1.0;
        d_eff[b][0] = s * blocks[b].d_fac_at(cell);
    }
    std::vector<double> basis_scratch;
    std::vector<std::pair<int, double>> multi_scratch;
    result.eta_mean.resize(N);
    std::vector<std::vector<double>> dense_fields(blocks.size());
    for (std::size_t b = 0; b < blocks.size(); ++b) {
        if (blocks[b].contrib_kind == BlockContribKind::DENSE_BASIS)
            dense_basis_field(blocks[b], N, 0, cell, result.mode.data() + blocks[b].start, dense_fields[b]);
    }
    for (int i = 0; i < N; ++i)
        result.eta_mean[i] = joint_row_eta_value(result.mode, parsed[0], 0, i,
            blocks, cell, d_eff, basis_scratch, multi_scratch, &dense_fields);
}

void nl_attach_fitted_eta_single_arm(
    Rcpp::List& out,
    const std::vector<JointArm>& arms,
    const std::vector<ParsedArm>& parsed,
    const std::vector<LatentBlock>& blocks
) {
    if (arms.size() != 1 || !out.containsElementNamed("modes")) return;
    Rcpp::NumericMatrix modes = out["modes"];
    const int ng = modes.nrow();
    const int N  = arms[0].N;
    const int B  = static_cast<int>(blocks.size());
    Rcpp::NumericVector log_marginal =
        out.containsElementNamed("log_marginal")
        ? Rcpp::as<Rcpp::NumericVector>(out["log_marginal"])
        : Rcpp::NumericVector();
    const bool have_lm = (log_marginal.size() == ng);
    const bool retained = out.containsElementNamed("fitted_eta");
    Rcpp::NumericMatrix fitted_eta = retained
        ? Rcpp::as<Rcpp::NumericMatrix>(out["fitted_eta"]) : Rcpp::NumericMatrix(ng, N);
    for (int k = 0; k < ng; k++) {
        bool ready = retained;
        for (int i = 0; ready && i < N; ++i) ready = R_finite(fitted_eta(k, i));
        if (ready) continue;
        bool ok = !have_lm || R_finite(log_marginal[k]);
        for (int b = 0; ok && b < B; b++) {
            if (blocks[b].prep && !blocks[b].prep(k)) { ok = false; break; }
        }
        if (!ok) {
            for (int i = 0; i < N; i++) fitted_eta(k, i) = NA_REAL;
            continue;
        }
        LaplaceResult result;
        result.mode.resize(modes.ncol());
        for (int j = 0; j < modes.ncol(); ++j) result.mode[j] = modes(k, j);
        result.log_marginal = have_lm ? log_marginal[k] : 0.0;
        nl_retain_fitted_eta_single_arm(result, k, arms, parsed, blocks);
        for (int i = 0; i < N; i++) fitted_eta(k, i) = result.eta_mean[i];
    }
    out["fitted_eta"] = fitted_eta;
}

} // namespace tulpa
