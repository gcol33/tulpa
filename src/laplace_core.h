// laplace_core.h
// Core Laplace approximation engine for tulpa
// Implements nested Laplace approximation for latent Gaussian models

#ifndef TULPA_LAPLACE_CORE_H
#define TULPA_LAPLACE_CORE_H

#include <Rcpp.h>
#include <limits>
#include <string>
#include <vector>
#include "laplace_likelihoods.h"

namespace tulpa {

// ---------------------------------------------------------------------
// Laplace approximation core
// ---------------------------------------------------------------------

// Result structure for Laplace mode finding.
//
// `mode` is `std::vector<double>` rather than `Rcpp::NumericVector` so the
// solver can populate it inside an OpenMP parallel region — Rf_allocVector
// is not thread-safe (run_nested_laplace_grid relies on this).
struct LaplaceResult {
  bool device_cpu_recovered = false;
  // Initialized in-class, not by each construction site: a site that
  // default-constructs one and sets log_marginal alone would otherwise leave
  // three fields read from indeterminate storage (gcol33/tulpa#705). Every
  // site that sets all four is unchanged by the initializers.
  std::vector<double> mode;         // Mode of latent field x*(theta)
  double log_det_Q = 0.0;           // Log determinant of posterior precision
  double log_marginal = -std::numeric_limits<double>::infinity();
  int n_iter = 0;                   // Newton iterations used
  bool converged = false;           // Convergence flag
  // Whether the factor left live for back-solves is the CHOLMOD one in the
  // caller's solver (true) or the dense one in its scratch (false).
  bool sparse_factor_live = false;

  // Achieved residual: max_j |d(log p(y|x,theta) + log p(x|theta))/dx_j| at the
  // reported mode. The solve's convergence flag says the STOPPING RULE was met;
  // this says how stationary the point it stopped at actually is, which is a
  // different question and the one every downstream quantity that differentiates
  // through the mode depends on. The Laplace log-marginal only feels a mode
  // error quadratically, but its theta-gradient feels it linearly (log|H| is not
  // stationary in x), so a residual that is negligible for the fit itself can
  // still cost the outer gradient several digits -- see .laplace_exact_core(),
  // which declines rather than differentiate through a mode that did not settle.
  // Every driver re-scatters grad at the returned mode for the log-determinant,
  // so this is read off that pass at no extra cost.
  double score_max = 0.0;

  // Newton decrement at the returned point, g' H^-1 g on the matrix a Newton
  // step there would solve with. Half of it is what one more step would add to
  // the log joint to second order, so a solve stopped short of its mode reports
  // how far short. The cheap-pass screen reads it: a truncated solve's
  // log-marginal is lowest exactly where the inner mode moved most from its warm
  // start, and ranking cells on that value alone pruned the outer mode of the
  // full 25 km occu_cover fit, whose cells take ~250 inner iterations
  // (gcol33/tulpa#919). NaN where the final pass had no PD factor to solve with.
  double newton_decrement = std::numeric_limits<double>::quiet_NaN();

  // The log-joint gain that step actually delivers (newton_step_gain). The
  // screen credits a truncated solve with the smaller of this and half the
  // decrement, since the quadratic prediction is unbounded away from the mode.
  // NaN where no step was formed or its trial point is not finite.
  double newton_step_gain = std::numeric_limits<double>::quiet_NaN();

  // Whether the Hessian at the returned point is the positive-definite matrix
  // the Laplace expansion needs. False where the final factorization had to
  // condition it -- a diagonal load or an eigenvalue clamp -- or could not
  // factor it at all: the reported log-determinant is then of a DIFFERENT matrix
  // than the scatter built, and the inverse of that matrix is not a posterior
  // covariance, which is why the stored precision and the marginal covariance
  // blocks are withheld there. True on every solve whose first factorization
  // succeeded, which is every solve at a PD Hessian.
  bool hessian_pd_at_mode = true;

  // The final factorization had to condition the Hessian to succeed -- a
  // cumulative diagonal load (the LM escalation ladder) or an eigenvalue clamp.
  // Distinct from hessian_pd_at_mode, which on the sum-to-zero path reads the
  // DIRECT factor of the pinned matrix instead: escalation is the normal case
  // there, because the rank-1 pins are deliberately left off the stored H, so a
  // conditioned solve on that path is not a solve at a non-PD point. What this
  // records is the mechanical fact, so a caller can tell an export taken from a
  // conditioned factorization apart from one that never needed conditioning.
  // The exported precision and the fixed-effect block are snapshots taken
  // BEFORE the escalation either way.
  bool pd_conditioned = false;

  // The sum-to-zero log-determinant fell back. On that path the reported
  // -0.5 log|B| is read from the block-Schur factor of B = H + sum_k coef_k
  // 1_k 1_k', the pinned matrix; where B is not PD both readers keep the
  // PD-enforced log-determinant instead, which is a real determinant of
  // H + lambda I after the LM escalation ladder and not of B. The escalation is
  // the normal case on this path rather than the exception, so the two are not
  // close, and the value weights the outer hyperparameter grid: a cell that fell
  // back is reweighted against its neighbours. True where that happened, so the
  // count is reportable instead of the substitution being silent.
  bool s2z_log_det_fallback = false;

  // The field block of the pinned matrix was not PD at the final pass, so the
  // block-Schur factor read B through an LDL' factor of that block and its
  // inertia. Where B itself is PD the value is exact either way; where it is
  // not, s2z_log_det_fallback is set too. True where that happened, so the
  // count is reportable.
  bool s2z_field_indefinite = false;

  // The solve never started: the penalized objective was non-finite at the
  // supplied latent start and the feasibility sweep (make_start_feasible) found
  // no interior point. This is distinct from converged = false, which means the
  // solve ran and did not reach the tolerance. It is reported as a flag rather
  // than thrown because the solver runs inside OpenMP parallel regions, where an
  // Rcpp::stop escaping the structured block is std::terminate; the R side turns
  // it into an error. Reachable only for a likelihood whose domain excludes the
  // start, i.e. the eta > 0 links.
  bool start_infeasible = false;

  // Q at the mode in CSC lower-triangle. Populated only when the Newton
  // solver is called with store_Q = true (default false). Q_csc_n == 0
  // means "not stored". When stored, Q_csc_p has length Q_csc_n + 1 and
  // Q_csc_i / Q_csc_x both have length Q_csc_p[Q_csc_n] (the nnz of the
  // lower triangle including the diagonal). Format matches the dgCMatrix
  // / cholmod_sparse stype = -1 convention.
  std::vector<int>    Q_csc_p;
  std::vector<int>    Q_csc_i;
  std::vector<double> Q_csc_x;
  int                 Q_csc_n = 0;
  // The sum-to-zero pins the stored Q leaves off (folded at solve time), as
  // the soft rows of the cell's CellConstraintRows: row g holds the 0-based
  // latent indices Q_soft_idx[Q_soft_ptr[g] .. Q_soft_ptr[g + 1]), each with
  // weight 1, and Q_soft_D is their k x k precision, row-major. Empty when
  // the stored Q holds every pin.
  std::vector<int>    Q_soft_ptr;
  std::vector<int>    Q_soft_idx;
  std::vector<double> Q_soft_D;

  // Marginal posterior-covariance blocks of the latent field: each block is a
  // diagonal block of H^{-1} (the FULL inverse, so cross-coupling with the
  // fixed effects and other blocks is marginalized out). Populated only when
  // the solver is called with a non-empty inv-block layout (default empty).
  // `re_cov_block_sizes[b]` is the side length m_b of block b; `re_cov_flat`
  // is the column-major concatenation of the blocks (block b occupies
  // m_b * m_b entries). Empty `re_cov_block_sizes` means "not computed".
  // Used by the EM M-step for a full random-effect covariance, which needs
  // Cov(u_g | y, Sigma) per group.
  std::vector<double> re_cov_flat;
  std::vector<int>    re_cov_block_sizes;

  // Per-row predictive variance of the linear predictor at the mode,
  // var(eta_r | theta, y), rows arm-major. Filled by the joint Newton loops when
  // the driver asks for it (JointEtaVarRequest); empty means "not requested",
  // NaN where the precision at the mode is not the covariance of anything (a
  // non-PD Hessian) or a solve failed.
  std::vector<double> eta_var;
  // Linear predictor at the reported mode, retained while its cell loading is live.
  std::vector<double> eta_mean;
  // The linear predictor's shift under the cell's leading-order mean shift,
  // a_r' inner_mean_shift per row (rows arm-major), when the variance pass
  // formed the shift and its request keeps it (JointEtaVarRequest::keep_eta_shift).
  std::vector<double> eta_shift;

  // Inner-Laplace skewness diagnostic (Rue, Martino & Chopin 2009, JRSSB
  // 71(2) Sec 3.2.3, eq. 21's cubic term, generalized to tulpa's eta =
  // compute_eta(x) representation -- see src/inner_laplace_skew.h for the
  // derivation). `inner_skew[k]` is gamma_3 for latent index
  // `inner_skew_idx[k]`, i.e. the leading-order skewness estimate of the true
  // conditional posterior pi(x_i | theta, y) under the Gaussian (inner
  // Laplace) approximation; NaN means "not computable" (an unidentified
  // component, or a likelihood contribution without a registered
  // third-derivative). Populated only when the solver is called with
  // compute_skew = true (default false). `inner_skew_dropped` counts
  // (i, observation) contributions skipped for a non-finite third
  // derivative -- a nonzero count does not invalidate the other entries, but
  // is surfaced so the caller can say how many were skipped.
  // WHY nothing was computable, when nothing was. NaN alone
  // says "not computable" without separating a structural impossibility (a
  // coupled multi-process likelihood has no single per-observation term this
  // formula scores, so it can NEVER be scored) from a transient one (a
  // finite-difference that failed numerically) -- and a fit reporting the
  // former was read as the caller having switched the diagnostic off. Empty
  // when at least one index scored. Vocabulary: "no_probe_indices",
  // "coupled_arm" (a joint fit whose scorable arms all declined),
  // "curvature3_unavailable" (no registered third derivative / no
  // eta_weights_fn), "no_finite_contribution" (an oracle existed but nothing
  // finite reached any probed index), plus the four reasons a driver settles
  // before either diagnostic runs, which decline the importance curve too
  // (inner_probe_decline, inner_laplace_skew.h): "not_converged" (the solve
  // stopped short of a mode, so there is no point to expand about and no
  // Gaussian at a mode to score), and on the sparse joint path
  // "pd_eigen_clamp", "s2z_rank1_factor" and "factor_unavailable", each naming
  // a way the factor the probes read holds a different matrix than the one the
  // solve stepped with.
  // `inner_skew_arms_declined` lists the joint arms with no oracle at all
  // (0-based here, 1-based on the R side), so a PARTIALLY scored joint fit
  // names which arms were left out.
  // The companion LOCATION term: `inner_skew_gamma1[k]` is
  // Rue, Martino & Chopin's gamma^(1) at the same latent index, the first-order
  // coefficient of eq. (12)'s DENOMINATOR along the same conditional-mean curve.
  // Same layout, same NaN-means-not-computable rule. Empty when the pass did not
  // run at all, with `inner_skew_gamma1_declined` carrying the reason
  // ("eta_var_budget" for a field past INNER_ETA_VAR_MAX_SOLVES,
  // "eta_var_solve_failed", "multi_eta_unit" for a widened or coupled unit).
  std::vector<double> inner_skew;
  std::vector<double> inner_skew_gamma1;
  std::string         inner_skew_gamma1_declined;
  std::vector<int>    inner_skew_idx;
  int                 inner_skew_dropped = 0;
  std::string         inner_skew_declined;
  std::vector<int>    inner_skew_arms_declined;
  // The leading-order offset of the latent posterior mean from the reported
  // mode, one entry per latent coordinate, in the coordinates `mode` is
  // presented in (inner_laplace_skew.h, THE MEAN SHIFT). Formed alongside the
  // skewness diagnostic on the single-arm loop; empty otherwise, with
  // `inner_mean_shift_declined` naming why when the pass ran and could not
  // form it.
  std::vector<double> inner_mean_shift;
  std::string         inner_mean_shift_declined;

  // Inner-Laplace importance k-hat raw material (see
  // src/inner_laplace_is.h). Populated alongside the skewness diagnostic, from
  // the same probe indices and the same conditional-curve solve, but needing no
  // likelihood derivative at all -- so it is available where the cubic term
  // declines. `inner_is_z` are the standardized proposal draws (one shared set),
  // `inner_is_log_joint` the joint log density along each probed index's
  // conditional-mean curve at those draws, laid out column-major as
  // [n_draws x n_probe] against `inner_skew_idx`, and `inner_is_sigma` the
  // per-index conditional SD (NaN where the probe column could not be solved).
  // The Pareto fit that turns these into a k-hat is the shared R primitive.
  std::vector<double> inner_is_z;
  std::vector<double> inner_is_log_joint;
  std::vector<double> inner_is_sigma;
  std::string         inner_is_declined;

  // Metropolis offsets in column-major order against 0-based `debias_idx`:
  // selected coordinates for the fast surface, the full latent for exact MH.
  // `debias_sigma_ss` is the selected Gaussian covariance for recombination.
  // Exact outer correction carries IS summaries and raw log ratios.
  // `debias_declined` records an unusable mode, factor or constraint geometry.
  std::vector<int>    debias_idx;
  std::vector<double> debias_draws;
  std::vector<double> debias_sigma_ss;
  int                 debias_n_kept = 0;
  double              debias_accept = 0.0;
  double              debias_scale = 0.0;
  std::string         debias_declined;
  std::vector<double> debias_importance;
  std::vector<double> debias_importance_log_weights;

  // Corrected integrated Laplace (see src/inner_cila.h).
  // Populated only when the solver is called with an active request: the M
  // unnormalized log importance ratios of draws from this cell's inner
  // Gaussian, the leading latent prefix of each draw (`cila_fixed`,
  // column-major [M x cila_n_fixed], presented under whatever fold the loop
  // presents its mode under), and the corrected cell log-marginal
  // logmeanexp(cila_log_w). `cila_requested` separates "the correction was
  // asked for and produced nothing" from "it was never asked for", so
  // `cila_declined` is read as a reason rather than as silence.
  bool                cila_requested = false;
  std::vector<double> cila_log_w;
  std::vector<double> cila_fixed;
  double              cila_log_marginal =
                          std::numeric_limits<double>::quiet_NaN();
  int                 cila_n_points = 0;
  int                 cila_n_fixed = 0;
  int                 cila_variant = 0;
  std::string         cila_declined;
  std::string         cila_fallback;
};

// An infeasible grid cell carries zero mass and retains the warm start.
inline LaplaceResult infeasible_cell(const std::vector<double>& previous, int n_x) {
  LaplaceResult result;
  if (static_cast<int>(previous.size()) == n_x) result.mode = previous;
  else result.mode.assign(n_x, 0.0);
  return result;
}

// Attach a flat column-major buffer as a [rows x cols] NumericMatrix under
// `name`, when both dimensions are positive and the buffer holds exactly
// rows * cols values; otherwise the field is left off.
inline void attach_colmajor_matrix(Rcpp::List& out, const char* name,
                                   const std::vector<double>& v,
                                   int rows, int cols) {
  if (rows <= 0 || cols <= 0 ||
      v.size() != static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols))
    return;
  Rcpp::NumericMatrix m(rows, cols);
  for (std::size_t e = 0; e < v.size(); e++) m[e] = v[e];
  out[name] = m;
}

// Emit the subspace-debias fields onto a result list, when the solver ran the
// correction. One attach point, mirroring attach_inner_is_fields below.
inline void attach_debias_fields(Rcpp::List& out, const LaplaceResult& res) {
  if (res.debias_idx.empty()) return;
  const int q = static_cast<int>(res.debias_idx.size());
  Rcpp::IntegerVector idx_r(q);
  for (int b = 0; b < q; b++) idx_r[b] = res.debias_idx[b] + 1;
  out["debias_idx"] = idx_r;
  out["debias_accept"] = res.debias_accept;
  out["debias_scale"] = res.debias_scale;
  out["debias_declined"] = res.debias_declined;
  if (!res.debias_importance.empty()) out["debias_importance"] = res.debias_importance;
  if (!res.debias_importance_log_weights.empty())
    out["debias_importance_log_weights"] = res.debias_importance_log_weights;
  attach_colmajor_matrix(out, "debias_draws", res.debias_draws,
                         res.debias_n_kept, q);
  attach_colmajor_matrix(out, "debias_sigma_ss", res.debias_sigma_ss, q, q);
}

// Emit the corrected-integrated-Laplace fields onto a result list, when the
// correction was requested. Written even when it declined, so the reason
// reaches the fit instead of the fields simply being absent.
inline void attach_cila_fields(Rcpp::List& out, const LaplaceResult& res) {
  if (!res.cila_requested) return;
  out["cila_log_marginal"] = res.cila_log_marginal;
  out["cila_n_points"]     = res.cila_n_points;
  out["cila_variant"]      = res.cila_variant;
  out["cila_declined"]     = res.cila_declined;
  out["cila_fallback"]     = res.cila_fallback;
  if (!res.cila_log_w.empty()) out["cila_log_w"] = res.cila_log_w;
  attach_colmajor_matrix(out, "cila_fixed", res.cila_fixed,
                         res.cila_n_points, res.cila_n_fixed);
}

// Emit the inner-Laplace importance-curve fields onto a result list, when the
// solver computed them. One attach point for the single-fit contract
// (laplace_result_to_list) and the grid driver's per-cell emitters
// (nested_laplace_grid.h), so the R side reads one set of names everywhere.
void attach_inner_is_fields(Rcpp::List& out, const LaplaceResult& res);

// Convert LaplaceResult to Rcpp::List. Single source of truth used by every
// laplace_core* R export. Rcpp wraps std::vector<double> implicitly into a
// fresh NumericVector at the boundary.
Rcpp::List laplace_result_to_list(const LaplaceResult& result);

} // namespace tulpa

#endif // TULPA_LAPLACE_CORE_H
