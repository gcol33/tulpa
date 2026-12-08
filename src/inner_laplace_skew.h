// inner_laplace_skew.h
//
// Inner-Laplace skewness diagnostic: the cubic (skewness) term of the
// simplified-Laplace correction, Rue, Martino & Chopin (2009) JRSSB 71(2)
// Sec 3.2.3, eq. (18)-(21), generalized from their augmented representation
// (x_j == eta_j, one latent coordinate per observation, so removing a row of
// the joint precision has a clean interpretation) to tulpa's general
// eta = compute_eta(x) linear-predictor representation, where one latent
// component can load onto several observations and vice versa.
//
// DERIVATION. For a fixed latent index i, standardize x_i^(s) = (x_i -
// mu_i)/sigma_i and follow the Gaussian-conditional-mean curve
// x_{-i}(x_i) = E_piG(x_{-i} | x_i), which is linear in x_i (standard
// Gaussian regression) and passes through the joint mode at x_i = mu_i.
// Taylor-expanding the JOINT log density (the numerator of eq. 12) along
// this curve: the linear term vanishes because the curve passes through the
// mode of the full joint density; the quadratic term reproduces the
// Gaussian approximation by construction; the cubic term is
//
//   (1/6) (x_i^(s))^3 * sum_j l_j'''(eta_j) * b_ij^3
//
// where b_ij = d(eta_j)/d(x_i) * sigma_i is the (standardized) response of
// eta_j to a unit move of x_i along the curve, and l_j''' is the third
// derivative of observation j's log-likelihood at the mode. This numerator
// term is the WHOLE cubic coefficient: the paper's denominator expansion
// (eq. 19-20) is carried to first order only and contributes solely to the
// location-shift term gamma_1, never to gamma_3 -- see the gamma_1 section
// below.
//
// Writing H for the converged Newton Hessian (posterior precision) and
// Sigma = H^{-1}: b_ij * sigma_i = d(eta_j)/d(x_i) * sigma_i^2 is exactly
// the j-th entry of u_i := eta(mode + Sigma e_i) - eta(mode), an AFFINE
// difference (so any additive offset baked into compute_eta cancels
// exactly). With v_i solving H v_i = e_i (so v_i = Sigma e_i, sigma_i^2 =
// v_i[i]) and u_i = compute_eta(mode + v_i) - compute_eta(mode):
//
//   gamma_3(i) = sigma_i^{-3} * sum_j l_j'''(eta_j) * u_{i,j}^3
//
// gamma_3(i) is the leading-order (Edgeworth-type) estimate of the skewness
// (third standardized cumulant) of the true conditional posterior
// pi(x_i | theta, y) relative to the Gaussian (inner Laplace)
// approximation: for a nearly-Gaussian log-density with cumulants
// (0, 1, kappa_3, ...), log f(z) = -z^2/2 + (kappa_3/6) (z^3 - 3z) + ...,
// so the coefficient of z^3/6 IS the third cumulant to leading order
// (Barndorff-Nielsen & Cox 1989, saddlepoint / Edgeworth expansions).
//
// VERIFICATION AGAINST THE PAPER. In the paper's own augmented
// representation (x_j == eta_j literally), u_{i,j} = v_i[j] = Sigma_ij, so
// b_ij = Sigma_ij / sigma_i. Their a_ij is defined by
// (E[x_j|x_i] - mu_j)/sigma_j = a_ij (x_i - mu_i)/sigma_i, which gives
// a_ij = Sigma_ij / (sigma_i sigma_j), i.e. sigma_j a_ij = Sigma_ij/sigma_i =
// b_ij: this formula reduces EXACTLY to eq. (21)'s gamma_3 = sum_j d_j^(3)
// {sigma_j a_ij}^3 in that special case.
//
// UNITS WITH SEVERAL LINEAR PREDICTORS. The step from the joint log density to
// `sum_j l_j'''(eta_j) u_j^3` above assumes the data log-likelihood is a
// separable sum of one-eta terms. A unit that reads several linear predictors at
// once -- a zero-inflation mixture's (count, zi) pair, a CellCouplingSpec cell's
// arms -- has no such per-eta third derivative, but the expansion itself is
// unchanged: it is still the cubic Taylor coefficient along the same curve, and
// only the contraction widens, to
//
//   gamma_3(i) = sigma_i^{-3} sum_units sum_{a,b,c} T^{abc} u^a u^b u^c
//
// with T^{abc} the unit's third derivative in its linear predictors. The
// separable case is K = 1 coordinates per unit, where the triple sum has one
// term, T^{111} = l''', and the formula reduces to the line above term for term.
// curvature3_contract.h derives and implements the wider contraction; the two
// oracle shapes reach this file through Curvature3Oracle (per-observation) and
// CellCubic3Fn (per coupled cell).
//
// THE LOCATION TERM gamma_1. eq. (18) is the NUMERATOR of
// eq. (12); the denominator contributes -(1/2) log|H_{-i,-i}(x_i)| to the log
// density, and the first-order coefficient of THAT along the same curve is the
// paper's gamma^(1) (eq. 19-21). In the general representation the moving
// matrix is
//
//   H_{-i,-i}(x_i) = A_{-i}' diag(w(eta(x_i))) A_{-i} + P_{-i,-i},
//
// with w_j = -l_j''(eta_j), so d log|M| = tr(M^{-1} dM) gives
//
//   d/dx_i^(s) [ -(1/2) log|H_{-i,-i}| ]
//     = -(1/2) sum_j [A_{-i} H_{-i,-i}^{-1} A_{-i}']_jj * (dw_j/dx_i^(s))
//     = +(1/2) sum_j l_j'''(eta_j) * var(eta_j | x_i) * b_ij,
//
// because dw_j/dx_i^(s) = -l_j'''(eta_j) b_ij, and the bracket IS
// var_piG(eta_j | x_i): conditioning a N(mode, Sigma) on x_i leaves x_{-i} with
// precision H_{-i,-i}, and eta_j - a_ij x_i is the linear form a_{-i,j}' x_{-i}.
// So
//
//   gamma_1(i) = (1/2) sum_j l_j'''(eta_j) * var(eta_j | x_i) * u_{i,j} / sigma_i,
//   var(eta_j | x_i) = s_j - u_{i,j}^2 / sigma_i^2,   s_j := [A Sigma A']_jj,
//
// the second line being Gaussian conditioning on the pair (eta_j, x_i), whose
// covariance is (s_j, u_{i,j}; u_{i,j}, sigma_i^2). Substituting the second line
// into the first and recognising the cubic sum gives the form this file
// evaluates, which needs no per-index conditional variance at all:
//
//   gamma_1(i) = (1/2) [ (1/sigma_i) sum_j l_j'''(eta_j) s_j u_{i,j}
//                        - gamma_3(i) ].
//
// The ONLY quantity here that gamma_3 does not already produce is s_j, the
// marginal variance of the linear predictor, and it does not depend on the
// probed index -- one pass per fit, shared across every index (see
// inner_eta_var_scan below).
//
// VERIFICATION AGAINST THE PAPER. At A = I (x_j == eta_j) with a GMRF prior:
// s_j = sigma_j^2, u_{i,j} = Sigma_ij, so var(eta_j | x_i) =
// sigma_j^2 {1 - corr(x_i, x_j)^2}, and b_ij = Sigma_ij / sigma_i =
// sigma_j a_ij as above. Substituting reproduces eq. (21)'s first line term for
// term. The j = i term needs no exclusion: eta_i is a deterministic function of
// x_i there, so var(eta_i | x_i) = 0 and the paper's `j in I\i` restriction
// falls out of the general formula rather than being imposed on it.
//
// CONDITIONAL MODE vs CONDITIONAL MEAN. eq. (12)'s denominator is pi_GG
// evaluated at x*_{-i}(x_i), which the paper's modification (13) replaces by the
// Gaussian conditional mean; eq. (19) then reads the value at pi_GG's own mean,
// dropping the quadratic-form penalty between the two. That penalty cannot
// disturb gamma_1: both curves pass through the joint mode at x_i = mu_i AND
// share their first derivative there (differentiating the stationarity condition
// gives dx*_{-i}/dx_i = -H_{-i,-i}^{-1} H_{-i,i}, which is the Gaussian
// conditional-mean slope), so their difference is O((x_i^(s))^2) and the penalty
// is O((x_i^(s))^4) -- past the order the expansion keeps.
//
// SCOPE. gamma_1 is computed for a SEPARABLE likelihood (one eta per unit, the
// `scalar` oracle), which covers every built-in family and every single-process
// LikelihoodSpec, and DECLINES (NaN, never 0) for a unit reading several linear
// predictors at once. The expansion there is unchanged and the contraction
// widens exactly as the cubic one does:
//
//   gamma_1(i) = (1/2) [ (1/sigma_i) sum_units sum_{a,b,c} T^{abc} S_u^{ab} u^c
//                        - gamma_3(i) ],
//
// with S_u the unit's K x K marginal eta covariance block. The one piece this
// engine does not yet have is an oracle contracting T against a MATRIX in two
// slots and a vector in the third; Curvature3Oracle::unit and CellCubic3Fn both
// contract the same vector three times, so the widened term is not reachable
// from them and is left unattempted rather than approximated. Note the
// contraction itself is CHEAPER than the cubic one: by
// sum_{abc} T^{abc} S^{ab} u^c = <S, d/ds L''(e + s u)>_F it is ONE central
// difference of the unit's Hessian per unit, against the cubic term's 2K.
//
// WHAT BUILDING IT WOULD BUY, measured before anyone starts. On the coupled
// occupancy fixture the location term was computed OUTSIDE the engine from the
// fixture's own R log posterior by its definition, and the corrected marginal
// scored against exact quadrature over 400 prior-predictive replicates
// (dev_notes/issue354). At one configuration (40 cells x 8 visits) it turns a
// loss into a gain on both coefficients, paired CRPS t +2.31 -> -2.08 and
// +0.96 -> -2.30, recovering about 65% of what the exact posterior achieves; at
// another (100 x 4) it moves the same way and does not reach significance
// (t -1.07, -1.37). So the return is real but configuration-dependent, and it
// is NOT the location term that dominates there: gamma_1 is near zero on the
// occupancy coordinate (median 0.0019), gamma_3 / 2 does essentially all of the
// centre, and gamma_1 ALONE leaves the centre marginally WORSE than the
// uncorrected mode at both configurations (108.9 against 99.4, and 57.3 against
// 55.3, in summed standardized distance to the exact marginal mean). What
// limits the coupled case is gamma_3 itself, pinned in test-inner-skew.R at
// 0.4-0.7 of the exact skewness on that coordinate.
//
// THE MEAN SHIFT OF THE WHOLE LATENT VECTOR. The two terms place the mean of
// the standardized coordinate at gamma_1 + gamma_3 / 2 (expanding
// exp(-z^2/2 + gamma_1 z + (gamma_3/6) z^3) to the order kept), so the mean of
// x_i sits sigma_i (gamma_1(i) + gamma_3(i) / 2) from the mode. Substituting the
// two sums above, the gamma_3 halves cancel and
//
//   sigma_i (gamma_1(i) + gamma_3(i) / 2) = (1/2) sum_j l_j'''(eta_j) s_j u_{i,j},
//
// and since u_{i,j} = (A Sigma e_i)_j this is coordinate i of
//
//   delta = (1/2) Sigma A' (l''' * s),
//
// the leading-order mean of a latent Gaussian model with a log-concave
// likelihood (the Tierney-Kadane expansion of the posterior mean). It needs
// the same s_j, the vector g = A' (l''' * s) -- one eta difference per latent
// coordinate, g_k = sum_j (A e_k)_j l_j''' s_j -- and ONE solve, so every
// coordinate's centre costs what one probed index's gamma_3 costs. The per-index
// identity is what test-inner-skew.R checks it against.
//
// A closed-form quartic (kurtosis) term is not part of the paper's
// simplified-Laplace method: Sec 3.2.3's own discussion of symmetric
// heavy-tailed cases (Student-t) routes to a different, more expensive
// numerical procedure (the spline-corrected Gaussian, eq. 17) rather than a
// closed-form fourth-order term, so one is not fabricated here under the
// paper's name.

#ifndef TULPA_INNER_LAPLACE_SKEW_H
#define TULPA_INNER_LAPLACE_SKEW_H

#include "curvature3_contract.h"
#include "inner_laplace_probe.h"
#include "joint_inner_vcov.h"
#include "laplace_cholesky.h"
#include "row_classes.h"
#include "sparse_cholesky.h"
#include <Rcpp.h>
#include <cmath>
#include <cstddef>
#include <functional>
#include <limits>
#include <string>
#include <vector>

namespace tulpa {

// Cubic contraction over every coupled cell of a CellCouplingSpec fit, given the
// per-arm eta at the mode and at the probed point mode + v_i (so the direction is
// their difference). Built by build_cell_curvature3_tensor (cell_curvature3.h);
// declared here because this is where a joint fit stores it.
using CellCubic3Fn = std::function<double(const std::vector<Rcpp::NumericVector>&,
                                          const std::vector<Rcpp::NumericVector>&)>;

// The eta-marginal-variance pass costs one linear solve per LATENT coordinate,
// not per probed index, so it is bounded by the field size rather than by the
// probe scope. Past this many coordinates gamma_1 declines with
// `eta_var_budget` instead of turning a diagnostic into an O(n_x) solve sweep;
// gamma_3 and the inner k-hat are unaffected, since neither reads s_j.
constexpr int INNER_ETA_VAR_MAX_SOLVES = 5000;

struct InnerSkewOutcome {
  std::vector<double> gamma3;      // one entry per requested index, NaN = not computable there
  // The location term, same layout and the same NaN-means-not-computable rule.
  // Empty when the eta-variance pass did not run at all; `gamma1_declined` then
  // carries the reason from the vocabulary { eta_var_budget,
  // eta_var_solve_failed, multi_eta_unit } on top of whatever declined gamma_3.
  std::vector<double> gamma1;
  std::string         gamma1_declined;
  // delta = (1/2) Sigma A' (l''' * s), the leading-order offset of the latent
  // posterior mean from the mode, one entry per latent coordinate (see THE MEAN
  // SHIFT above). Empty when it was not formed, `mean_shift_declined` then
  // carrying the reason (gamma_1's vocabulary plus `nonfinite_curvature3`).
  // Formed by the single-arm probe; a joint cell forms its shift in its
  // variance pass (joint_cell_variance_pass), off the per-row variances that
  // pass already reads.
  std::vector<double> mean_shift;
  std::string         mean_shift_declined;
  int n_nonfinite_dropped = 0;    // (i, j) contributions skipped for a non-finite l'''_j
  // Why NOTHING was computable, when nothing was. Empty
  // when at least one index scored. A NaN says only "not computable"; the
  // reasons behind it are not interchangeable -- a coupled multi-process
  // likelihood may ship no way to reach a third derivative at all, while a
  // numerically failed finite difference is specific to one fit. The oracle
  // carries its own reason (Curvature3Oracle::declined) and it is reported
  // verbatim here rather than re-derived downstream.
  std::string declined;
  // Joint only: arms with no third-derivative oracle at all (0-based), so a
  // partially scored joint fit names which arms it left out.
  std::vector<int> arms_declined;
};

// The latent indices the inner-layer diagnostics probe: the caller's selection,
// or every index when none was named. `all_idx` is the caller's storage for the
// second case; the returned reference is valid for as long as it is.
inline const std::vector<int>& inner_probe_indices(
    int n_x, const std::vector<int>* requested, std::vector<int>& all_idx
) {
  if (requested) return *requested;
  all_idx.resize(static_cast<std::size_t>(n_x));
  for (int j = 0; j < n_x; j++) all_idx[j] = j;
  return all_idx;
}

// Record a probed subspace as unscored on BOTH inner-layer diagnostics, with the
// reason. Reached when something upstream of either one stopped them together --
// a solve that did not reach a mode, or a live factor that is of a different
// matrix than the one the step was taken with -- as opposed to the third
// derivative alone being unavailable, which leaves the importance curve running.
//
// The indices are written with NaN rather than left empty, because the result
// list keys the whole emission on them: an empty index vector is
// indistinguishable from the diagnostic never having been requested, and the
// reason never reaches the fit.
template <typename Result>
inline void inner_probe_decline(
    Result& result, const std::vector<int>& probe, const std::string& reason
) {
  const double NaN = std::numeric_limits<double>::quiet_NaN();
  result.inner_skew.assign(probe.size(), NaN);
  result.inner_skew_gamma1.assign(probe.size(), NaN);
  result.inner_skew_idx = probe;
  result.inner_skew_declined = reason;
  result.inner_skew_gamma1_declined = reason;
  result.inner_is_sigma.assign(probe.size(), NaN);
  result.inner_is_declined = reason;
}

// The marginal variance of the linear predictor, s_j = [A Sigma A']_jj, which
// gamma_1 needs and gamma_3 does not.
//
// compute_eta is a CLOSURE here, not a matrix, so A is never assembled. It is
// affine, so A e_k = eta(mode + e_k) - eta(mode) and A Sigma e_k =
// eta(mode + Sigma e_k) - eta(mode) are both exact eta differences, and
//
//   s_j = sum_{k=1}^{n_x} (A e_k)_j (A Sigma e_k)_j
//
// because the inner sum is a_j' Sigma a_j written out over the unit basis. That
// is exact -- no finite difference, no stochastic trace estimator -- and it uses
// only the full solves the live factor already serves, so it works unchanged on
// the dense and the CHOLMOD paths.
//
// `probe_direction()` writes eta at the current x_buf into the caller's probe
// buffer; `stash()` copies that buffer's offset from the mode into caller
// storage; `accumulate()` adds the elementwise product of the stash and the
// current offset into the caller's s. Splitting it this way keeps the buffer
// SHAPE (one flat vector for a single arm, one per arm for a joint fit) with the
// caller and the solve loop here.
//
// x_buf must hold `mode` on entry and is restored to it on return. Returns an
// empty string on success, or the decline reason.
template <typename ProbeFn, typename StashFn, typename AccumFn>
inline std::string inner_eta_var_scan(
    int n_x,
    const std::vector<double>& mode,
    DenseCholeskyScratch& chol,
    SparseCholeskySolver& sparse_solver,
    bool use_sparse,
    Rcpp::NumericVector& x_buf,
    ProbeFn probe_direction,
    StashFn stash,
    AccumFn accumulate,
    const InnerPinnedSolve* pinned = nullptr
) {
  if (n_x > INNER_ETA_VAR_MAX_SOLVES) return "eta_var_budget";

  std::vector<double> rhs(n_x, 0.0), v(n_x, 0.0), z_work;
  if (!use_sparse) z_work.assign(n_x, 0.0);

  for (int k = 0; k < n_x; k++) {
    x_buf[k] = mode[k] + 1.0;
    probe_direction();
    stash();
    x_buf[k] = mode[k];

    double sigma_k = 0.0;
    if (!inner_probe_column(n_x, k, chol, sparse_solver, use_sparse,
                            rhs, v, z_work, sigma_k, pinned)) {
      for (int t = 0; t < n_x; t++) x_buf[t] = mode[t];
      return "eta_var_solve_failed";
    }
    for (int t = 0; t < n_x; t++) x_buf[t] = mode[t] + v[t];
    probe_direction();
    accumulate();
    for (int t = 0; t < n_x; t++) x_buf[t] = mode[t];
  }
  return std::string();
}

// The per-eta weights of the mean shift, c_j = l3_j s_j (the third
// log-likelihood derivative times the eta marginal variance), for one block of
// rows. A row with s_j > 0 and a non-finite l3_j declines the whole vector:
// dropping its term would move every coordinate's centre by an unstated amount.
inline bool inner_shift_weights(const std::vector<double>& l3,
                                const std::vector<double>& eta_var,
                                std::vector<double>& c) {
  c.assign(eta_var.size(), 0.0);
  for (std::size_t j = 0; j < eta_var.size(); j++) {
    if (eta_var[j] == 0.0) continue;
    if (!std::isfinite(l3[j])) return false;
    c[j] = l3[j] * eta_var[j];
  }
  return true;
}

// delta = (1/2) Sigma A' c for a separable likelihood, given the weights
// c = l3 * s at the mode (inner_shift_weights). g_k = (A e_k)' c is read off the
// affine eta difference eta(mode + e_k) - eta(mode) through `contract()`, which
// returns sum_j (eta1_j - eta0_j) c_j over every row of every arm for the eta
// `fill_eta1()` just wrote; then one solve against the live factor (or the
// pinned solve of a constrained fit) gives delta.
//
// x_buf must hold `mode` on entry and is restored to it.
// Returns an empty string on success, or the decline reason.
template <typename FillEta1Fn, typename ContractFn>
inline std::string inner_mean_shift(
    int n_x,
    const std::vector<double>& mode,
    DenseCholeskyScratch& chol,
    SparseCholeskySolver& sparse_solver,
    bool use_sparse,
    Rcpp::NumericVector& x_buf,
    FillEta1Fn fill_eta1,
    ContractFn contract,
    std::vector<double>& delta,
    const InnerPinnedSolve* pinned = nullptr
) {
  std::vector<double> g(n_x, 0.0);
  for (int k = 0; k < n_x; k++) {
    x_buf[k] = mode[k] + 1.0;
    fill_eta1();
    x_buf[k] = mode[k];
    g[k] = 0.5 * contract();
  }
  std::vector<double> v(n_x, 0.0), z_work;
  if (!use_sparse) z_work.assign(n_x, 0.0);
  if (!inner_solve(n_x, chol, sparse_solver, use_sparse, g, v, z_work, pinned)) {
    return "mean_shift_solve_failed";
  }
  delta = std::move(v);
  return std::string();
}

// Store a skew probe's outcome on the inner result. One store for the
// single-arm and both joint Newton loops.
template <typename Result>
inline void inner_skew_store(Result& result, InnerSkewOutcome& sk,
                             const std::vector<int>& probe) {
  result.inner_skew = std::move(sk.gamma3);
  result.inner_skew_gamma1 = std::move(sk.gamma1);
  result.inner_skew_gamma1_declined = sk.gamma1_declined;
  result.inner_skew_idx = probe;
  result.inner_skew_dropped = sk.n_nonfinite_dropped;
  result.inner_skew_declined = sk.declined;
  result.inner_skew_arms_declined = sk.arms_declined;
}

// Store a cell's mean shift `delta`, formed at the Newton-converged point
// `pre_center_x`, carried into the presented coordinates through the loop's own
// (affine) centering fold, so `mode + inner_mean_shift` is the leading-order
// posterior mean in the coordinates `mode` is reported in. An empty `delta`
// stores `declined` as the reason. One store for the single-arm loop's probe
// and the joint loops' variance pass.
template <typename Result, typename CenterFn>
inline void inner_mean_shift_store(Result& result,
                                   const std::vector<double>& delta,
                                   const std::string& declined,
                                   const std::vector<double>& pre_center_x,
                                   Rcpp::NumericVector& work,
                                   CenterFn center_fn) {
  result.inner_mean_shift.clear();
  result.inner_mean_shift_declined = declined;
  if (delta.empty()) return;
  const int n_x = static_cast<int>(pre_center_x.size());
  std::copy(pre_center_x.begin(), pre_center_x.end(), work.begin());
  center_fn(work);
  result.inner_mean_shift.assign(work.begin(), work.begin() + n_x);
  for (int j = 0; j < n_x; j++) work[j] = pre_center_x[j] + delta[j];
  center_fn(work);
  for (int j = 0; j < n_x; j++)
    result.inner_mean_shift[j] = work[j] - result.inner_mean_shift[j];
}

// The right-hand side of the mean shift over a joint cell's rows,
// g = (1/2) A' (l3 * s): `L` holds each row's loading a_r = d eta_r / d x (arm
// 0's rows first, the layout joint_row_loadings writes), `l3` each row's third
// log-likelihood derivative at the mode and `var` its marginal variance s_r.
// Returns the decline reason, empty on success. A row whose variance did not
// form declines the whole vector, as a non-finite l3 does (inner_shift_weights).
inline std::string inner_shift_rhs_rows(const RowLoadings& L,
                                        const std::vector<double>& l3,
                                        const std::vector<double>& var,
                                        int n_x, std::vector<double>& g) {
  const int N = L.n_rows();
  if (static_cast<int>(l3.size()) != N || static_cast<int>(var.size()) != N)
    return "mean_shift_rows_misaligned";
  for (double s : var) if (!std::isfinite(s)) return "eta_var_failed";
  std::vector<double> c;
  if (!inner_shift_weights(l3, var, c)) return "nonfinite_curvature3";
  g.assign(n_x, 0.0);
  for (int r = 0; r < N; r++) {
    if (c[r] == 0.0) continue;
    for (std::size_t e = L.off[r]; e < L.off[r + 1]; e++)
      g[L.idx[e]] += 0.5 * c[r] * L.w[e];
  }
  return std::string();
}

// Did any probed index come back with a finite gamma_3?
inline bool inner_skew_any_scored(const std::vector<double>& gamma3) {
  for (double g : gamma3) if (std::isfinite(g)) return true;
  return false;
}

// Third-derivative oracles for a joint fit, carried WITH the reason any arm has
// none. Built by build_joint_curvature3_fns
// (laplace_newton_joint.h); the reason travels with the oracles rather than
// being re-derived downstream, so a decline can never lose its explanation on
// the way to the fit object.
//
// `arms` holds one per-observation oracle per arm, for the arms whose
// contribution IS a separable per-observation sum. `cell_cubic`, when set,
// covers the arms a CellCouplingSpec took over: their per-obs sum is excluded
// from the joint log-lik (`skip_arm`), and the cell tensor contraction replaces
// it here. The two are disjoint by construction -- an arm is
// either summed per observation or routed through the cell branch -- so they add
// rather than double-count.
struct JointCurvature3Oracles {
  std::vector<Curvature3Oracle> arms;
  CellCubic3Fn        cell_cubic;
  std::vector<int>    arms_declined;   // 0-based arms with no oracle
  std::string         declined;        // fit-level reason when NOTHING has one
  bool any() const {
    for (const auto& o : arms) if (o.any()) return true;
    return static_cast<bool>(cell_cubic);
  }
};

// The probe scan every gamma_3 variant runs: walk the requested latent indices,
// solve H v_i = e_i against the LIVE factor, evaluate eta at mode + v_i, and hand
// the caller's accumulator the two eta buffers. Only the accumulation over the
// data log-likelihood differs between the single-arm, multi-process and joint
// variants, so everything else lives here once.
//
// `fill_eta1` writes eta at the current `x_buf` into the caller's own buffer.
// `eta_buf0` is a PRECONDITION here, not something this scan fills: both callers
// need eta at the mode before they reach it (the l''' oracle and the eta-variance
// pass both read it), and the variance pass restores `x_buf` to `mode` on every
// exit, so re-running the caller's own fill would recompute the same values.
// `accumulate(dropped, any_finite, cross, cross_ok)` returns the un-normalised
// cubic sum for the current index; it must leave `any_finite` false when nothing
// finite reached it, so the index stays NaN rather than reading acc/sigma_i^3 ==
// 0 ("perfectly Gaussian"), which would be silently wrong.
// `cross` is the companion sum sum_j l_j''' s_j u_{i,j} gamma_1 reads, and
// `cross_ok` says whether EVERY contribution reached it (a widened unit or
// coupled cell contributes to the cubic sum and not to this one, so a fit
// carrying either declines gamma_1 rather than reporting a partial sum).
//
// x_buf must hold `mode` on entry and is restored to it on return, and the
// caller's eta-at-the-mode buffer must already be filled. Reuses the live factor
// (chol, dense fallback; or sparse_solver when use_sparse) without
// refactorizing -- the same pattern the inv_block_layout diagonal-block
// extraction in laplace_newton.h uses.
template <typename FillEta1Fn, typename AccumFn>
inline InnerSkewOutcome inner_skew_probe_scan(
    int n_x,
    const std::vector<double>& mode,
    DenseCholeskyScratch& chol,
    SparseCholeskySolver& sparse_solver,
    bool use_sparse,
    Rcpp::NumericVector& x_buf,
    const std::vector<int>& probe_idx,
    FillEta1Fn fill_eta1,
    AccumFn accumulate,
    bool have_eta_var,
    const InnerPinnedSolve* pinned = nullptr
) {
  InnerSkewOutcome out;
  out.gamma3.assign(probe_idx.size(), std::numeric_limits<double>::quiet_NaN());
  if (have_eta_var) {
    out.gamma1.assign(probe_idx.size(), std::numeric_limits<double>::quiet_NaN());
  }

  std::vector<double> rhs(n_x, 0.0), v(n_x, 0.0), z_work;
  if (!use_sparse) z_work.assign(n_x, 0.0);

  for (std::size_t idx = 0; idx < probe_idx.size(); idx++) {
    int i = probe_idx[idx];
    if (i < 0 || i >= n_x) continue;

    double sigma_i = 0.0;
    if (!inner_probe_column(n_x, i, chol, sparse_solver, use_sparse,
                            rhs, v, z_work, sigma_i, pinned)) {
      continue;
    }
    const double sigma2_i = v[i];

    for (int k = 0; k < n_x; k++) x_buf[k] = mode[k] + v[k];
    fill_eta1();

    bool any_finite = false, cross_ok = true;
    double cross = 0.0;
    const double acc =
        accumulate(out.n_nonfinite_dropped, any_finite, cross, cross_ok);
    if (!any_finite) continue;
    const double g3 = acc / (sigma_i * sigma2_i);  // sigma_i^-3
    out.gamma3[idx] = g3;
    if (have_eta_var && cross_ok && std::isfinite(cross) && std::isfinite(g3)) {
      out.gamma1[idx] = 0.5 * (cross / sigma_i - g3);
    }
  }

  for (int k = 0; k < n_x; k++) x_buf[k] = mode[k];  // restore
  if (!inner_skew_any_scored(out.gamma3)) out.declined = "no_finite_contribution";
  return out;
}

// Single-arm gamma_3. `oracle` is the third-derivative oracle for this fit's
// likelihood: `scalar` (l_j'''(eta_j) at the mode, or NaN where the likelihood
// has no registered third derivative) when the unit carries one eta, `unit` (the
// per-observation tensor contraction, curvature3_contract.h) when it carries
// `n_coords` of them laid out observation-major in eta as [i * n_coords + k] --
// the layout compute_eta_spec writes.
//
// compute_eta_fn(x, eta_out): the SAME closure convention laplace_newton_ll
// already uses (in-place write into eta_out, sized n_eta). x_buf / eta_buf0 /
// eta_buf1 are caller-supplied scratch (sized n_x, n_eta, n_eta).
template <typename ComputeEtaFn>
inline InnerSkewOutcome compute_inner_skew_gamma3(
    int n_x, int n_eta,
    const std::vector<double>& mode,
    DenseCholeskyScratch& chol,
    SparseCholeskySolver& sparse_solver,
    bool use_sparse,
    ComputeEtaFn compute_eta_fn,
    Rcpp::NumericVector& x_buf,
    Rcpp::NumericVector& eta_buf0,
    Rcpp::NumericVector& eta_buf1,
    const Curvature3Oracle& oracle,
    const std::vector<int>& probe_idx
) {
  // No oracle at all -- every index is "not computable", not "zero skew".
  // Without this early return the per-index loop below would see every l3[j] as
  // NaN, drop every contribution, and divide 0/sigma_i^3 = 0 into gamma3.
  if (probe_idx.empty()) {
    InnerSkewOutcome out;
    out.gamma3.assign(probe_idx.size(), std::numeric_limits<double>::quiet_NaN());
    out.declined = "no_probe_indices";
    out.gamma1_declined = out.declined;
    out.mean_shift_declined = out.declined;
    return out;
  }
  if (!oracle.any()) {
    InnerSkewOutcome out;
    out.gamma3.assign(probe_idx.size(), std::numeric_limits<double>::quiet_NaN());
    out.declined = oracle.declined.empty() ? std::string("no_oracle")
                                           : oracle.declined;
    out.gamma1_declined = out.declined;
    out.mean_shift_declined = out.declined;
    return out;
  }

  std::vector<double> l3;
  const int nc = (oracle.n_coords > 0) ? oracle.n_coords : 1;
  const int n_units = (nc > 0) ? (n_eta / nc) : 0;
  std::vector<double> u_unit(oracle.unit ? nc : 0, 0.0);

  auto fill_eta0 = [&]() {
    compute_eta_fn(x_buf, eta_buf0);
    if (oracle.scalar) {
      l3.assign(n_eta, std::numeric_limits<double>::quiet_NaN());
      for (int j = 0; j < n_eta; j++) l3[j] = oracle.scalar(j, eta_buf0[j]);
    }
  };
  auto fill_eta1 = [&]() { compute_eta_fn(x_buf, eta_buf1); };

  // eta at the mode first: the variance pass and the l''' evaluation both read
  // it, and every eta the two passes take is an offset from it.
  fill_eta0();

  // s_j = [A Sigma A']_jj. Only the separable (scalar) oracle can consume it --
  // see the SCOPE note -- so a widened unit does not pay for the pass either.
  std::vector<double> eta_var, stash;
  std::string var_declined = "multi_eta_unit";
  if (oracle.scalar) {
    eta_var.assign(n_eta, 0.0);
    stash.assign(n_eta, 0.0);
    var_declined = inner_eta_var_scan(
        n_x, mode, chol, sparse_solver, use_sparse, x_buf,
        fill_eta1,
        [&]() { for (int j = 0; j < n_eta; j++) stash[j] = eta_buf1[j] - eta_buf0[j]; },
        [&]() {
          for (int j = 0; j < n_eta; j++) {
            eta_var[j] += stash[j] * (eta_buf1[j] - eta_buf0[j]);
          }
        });
    if (!var_declined.empty()) eta_var.clear();
  }
  const bool have_var = !eta_var.empty();

  std::vector<double> mean_shift;
  std::string mean_shift_declined = var_declined;
  if (have_var) {
    std::vector<double> c;
    mean_shift_declined = !inner_shift_weights(l3, eta_var, c)
        ? std::string("nonfinite_curvature3")
        : inner_mean_shift(
              n_x, mode, chol, sparse_solver, use_sparse, x_buf, fill_eta1,
              [&]() {
                double acc = 0.0;
                for (int j = 0; j < n_eta; j++) {
                  if (c[j] != 0.0) acc += (eta_buf1[j] - eta_buf0[j]) * c[j];
                }
                return acc;
              },
              mean_shift);
  }

  auto accumulate = [&](int& dropped, bool& any_finite,
                        double& cross, bool& cross_ok) -> double {
    double acc = 0.0;
    if (oracle.scalar) {
      for (int j = 0; j < n_eta; j++) {
        double u = eta_buf1[j] - eta_buf0[j];
        if (u == 0.0) continue;
        double l3j = l3[j];
        if (!std::isfinite(l3j)) { dropped++; continue; }
        acc += l3j * u * u * u;
        if (have_var) cross += l3j * eta_var[j] * u;
        any_finite = true;
      }
      return acc;
    }
    cross_ok = false;
    const double* e0 = eta_buf0.begin();
    const double* e1 = eta_buf1.begin();
    for (int i = 0; i < n_units; i++) {
      const std::ptrdiff_t off = (std::ptrdiff_t)i * nc;
      bool moved = false;
      for (int k = 0; k < nc; k++) {
        u_unit[k] = e1[off + k] - e0[off + k];
        if (u_unit[k] != 0.0) moved = true;
      }
      if (!moved) continue;
      const double c = oracle.unit(i, e0 + off, u_unit.data());
      if (!std::isfinite(c)) { dropped++; continue; }
      acc += c;
      any_finite = true;
    }
    return acc;
  };

  InnerSkewOutcome out =
      inner_skew_probe_scan(n_x, mode, chol, sparse_solver, use_sparse,
                            x_buf, probe_idx, fill_eta1,
                            accumulate, have_var);
  out.gamma1_declined = var_declined;
  out.mean_shift = std::move(mean_shift);
  out.mean_shift_declined = mean_shift_declined;
  return out;
}

// Joint-arm generalization of compute_inner_skew_gamma3 above, for
// laplace_newton_joint.h / laplace_newton_joint_sparse.h's multi-arm Newton
// loops. A SEPARABLE joint fit (every arm's per-observation contributions
// summed) is the file header's own sum with j ranging over the union of
// (arm, observation) pairs instead of a single arm's rows, so the formula and
// its correctness proof carry over unchanged -- the same sum, not a new
// derivation.
//
// A genuinely COUPLED arm has its per-obs sum replaced by a CellCouplingSpec's
// evaluate_cell() term. Those arms are excluded from the per-observation sum
// (`skip_arm[k] == true` there, an empty `oracles.arms[k]` here, so their rows
// can never be scored against the wrong unused per-obs likelihood) and enter
// through `oracles.cell_cubic` instead: the cell tensor contraction of
// cell_curvature3.h, added once per probed index over all cells. The two terms
// partition the arms, so they add rather than double-count. Without a cell
// oracle a coupled arm simply contributes nothing, which is what a spec whose
// CellDerivs Hessian cannot be read gets.
//
// eta_buf0 / eta_buf1 are the per-arm scratch (NewtonScratchJoint's `etas` /
// `etas_tmp`), one Rcpp::NumericVector per arm sized to that arm's N.
// `oracles.arms` has one entry per arm (parallel to eta_buf0), and
// `oracles.declined` / `oracles.arms_declined` carry WHY an arm has none, so a
// partially or fully declined fit says which arms were left out and for what
// reason.
template <typename ComputeEtaJointFn>
inline InnerSkewOutcome compute_inner_skew_gamma3_joint(
    int n_x,
    const std::vector<double>& mode,
    DenseCholeskyScratch& chol,
    SparseCholeskySolver& sparse_solver,
    bool use_sparse,
    ComputeEtaJointFn compute_eta_joint_fn,
    Rcpp::NumericVector& x_buf,
    std::vector<Rcpp::NumericVector>& eta_buf0,
    std::vector<Rcpp::NumericVector>& eta_buf1,
    const JointCurvature3Oracles& oracles,
    const std::vector<int>& probe_idx,
    const InnerPinnedSolve* pinned = nullptr
) {
  const int n_arms = static_cast<int>(eta_buf0.size());
  if (probe_idx.empty() || !oracles.any()) {
    InnerSkewOutcome out;
    out.gamma3.assign(probe_idx.size(), std::numeric_limits<double>::quiet_NaN());
    out.arms_declined = oracles.arms_declined;
    if (probe_idx.empty()) {
      out.declined = "no_probe_indices";
    } else {
      out.declined = oracles.declined.empty() ? std::string("no_oracle")
                                              : oracles.declined;
    }
    out.gamma1_declined = out.declined;
    return out;
  }

  std::vector<std::vector<double>> l3(n_arms);
  std::vector<std::vector<double>> u_unit(n_arms);

  auto fill_eta0 = [&]() {
    compute_eta_joint_fn(x_buf, eta_buf0);
    for (int k = 0; k < n_arms; k++) {
      const int Nk = eta_buf0[k].size();
      if (k >= static_cast<int>(oracles.arms.size())) continue;
      const Curvature3Oracle& o = oracles.arms[k];
      if (o.scalar) {
        l3[k].assign(Nk, std::numeric_limits<double>::quiet_NaN());
        for (int j = 0; j < Nk; j++) l3[k][j] = o.scalar(j, eta_buf0[k][j]);
      } else if (o.unit) {
        u_unit[k].assign(o.n_coords > 0 ? o.n_coords : 1, 0.0);
      }
    }
  };
  auto fill_eta1 = [&]() { compute_eta_joint_fn(x_buf, eta_buf1); };

  fill_eta0();

  // Every arm that contributes must be separable for gamma_1 to be a complete
  // sum: a widened unit or a coupled cell reaches the cubic term and not this
  // one (see the SCOPE note), so one of either declines the whole location term.
  bool all_separable = !static_cast<bool>(oracles.cell_cubic);
  for (int k = 0; k < n_arms && all_separable; k++) {
    if (k >= static_cast<int>(oracles.arms.size())) continue;
    if (oracles.arms[k].unit) all_separable = false;
  }

  std::vector<std::vector<double>> eta_var(n_arms), stash(n_arms);
  std::string var_declined = "multi_eta_unit";
  if (all_separable) {
    for (int k = 0; k < n_arms; k++) {
      eta_var[k].assign(eta_buf0[k].size(), 0.0);
      stash[k].assign(eta_buf0[k].size(), 0.0);
    }
    var_declined = inner_eta_var_scan(
        n_x, mode, chol, sparse_solver, use_sparse, x_buf,
        fill_eta1,
        [&]() {
          for (int k = 0; k < n_arms; k++) {
            const int Nk = eta_buf0[k].size();
            for (int j = 0; j < Nk; j++) stash[k][j] = eta_buf1[k][j] - eta_buf0[k][j];
          }
        },
        [&]() {
          for (int k = 0; k < n_arms; k++) {
            const int Nk = eta_buf0[k].size();
            for (int j = 0; j < Nk; j++) {
              eta_var[k][j] += stash[k][j] * (eta_buf1[k][j] - eta_buf0[k][j]);
            }
          }
        },
        pinned);
    if (!var_declined.empty()) eta_var.assign(n_arms, std::vector<double>());
  }
  const bool have_var = all_separable && var_declined.empty();

  auto accumulate = [&](int& dropped, bool& any_finite,
                        double& cross, bool& cross_ok) -> double {
    double acc = 0.0;
    if (!have_var) cross_ok = false;
    for (int k = 0; k < n_arms; k++) {
      if (k >= static_cast<int>(oracles.arms.size())) continue;
      const Curvature3Oracle& o = oracles.arms[k];
      const int Nk = eta_buf0[k].size();
      if (o.scalar) {
        for (int j = 0; j < Nk; j++) {
          double u = eta_buf1[k][j] - eta_buf0[k][j];
          if (u == 0.0) continue;
          double l3kj = l3[k][j];
          if (!std::isfinite(l3kj)) { dropped++; continue; }
          acc += l3kj * u * u * u;
          if (have_var) cross += l3kj * eta_var[k][j] * u;
          any_finite = true;
        }
      } else if (o.unit) {
        const int nc = (o.n_coords > 0) ? o.n_coords : 1;
        const double* e0 = eta_buf0[k].begin();
        const double* e1 = eta_buf1[k].begin();
        for (int i = 0; i < Nk / nc; i++) {
          const std::ptrdiff_t off = (std::ptrdiff_t)i * nc;
          bool moved = false;
          for (int t = 0; t < nc; t++) {
            u_unit[k][t] = e1[off + t] - e0[off + t];
            if (u_unit[k][t] != 0.0) moved = true;
          }
          if (!moved) continue;
          const double c = o.unit(i, e0 + off, u_unit[k].data());
          if (!std::isfinite(c)) { dropped++; continue; }
          acc += c;
          any_finite = true;
        }
      }
    }
    if (oracles.cell_cubic) {
      const double c = oracles.cell_cubic(eta_buf0, eta_buf1);
      if (std::isfinite(c)) {
        acc += c;
        any_finite = true;
      } else {
        dropped++;
      }
    }
    return acc;
  };

  InnerSkewOutcome out =
      inner_skew_probe_scan(n_x, mode, chol, sparse_solver, use_sparse,
                            x_buf, probe_idx, fill_eta1, accumulate,
                            have_var, pinned);
  out.arms_declined = oracles.arms_declined;
  out.gamma1_declined = var_declined;
  return out;
}

// The rows a joint cell's mean shift reads: each row's third log-likelihood
// derivative at the mode, over every arm's rows in turn (the layout
// joint_row_loadings writes), or the reason the shift is not formed. The shift
// is the separable contraction (THE MEAN SHIFT above), so a unit reading
// several linear predictors or a coupled cell declines it (`multi_eta_unit`),
// as it declines gamma_1. An arm with no per-observation oracle contributes
// zero rows, as it contributes nothing to the separable sum.
struct JointShiftRows {
  bool                wanted = false;
  std::vector<double> l3;
  std::string         declined;
};

// `etas` is the per-arm eta at the Newton-converged point the shift expands
// about, filled by the caller.
inline JointShiftRows joint_shift_rows(const JointCurvature3Oracles& oracles,
                                       const std::vector<Rcpp::NumericVector>& etas) {
  JointShiftRows out;
  out.wanted = true;
  if (!oracles.any()) {
    out.declined = oracles.declined.empty() ? std::string("no_oracle")
                                            : oracles.declined;
    return out;
  }
  if (oracles.cell_cubic) { out.declined = "multi_eta_unit"; return out; }
  for (const auto& o : oracles.arms) {
    if (o.unit) { out.declined = "multi_eta_unit"; return out; }
  }
  const int n_arms = static_cast<int>(etas.size());
  for (int k = 0; k < n_arms; k++) {
    const int Nk = etas[k].size();
    const Curvature3Oracle* o =
        (k < static_cast<int>(oracles.arms.size()) && oracles.arms[k].scalar)
            ? &oracles.arms[k] : nullptr;
    for (int j = 0; j < Nk; j++)
      out.l3.push_back(o ? o->scalar(j, etas[k][j]) : 0.0);
  }
  return out;
}

// The rows a joint Newton loop's variance pass reads for the cell's mean shift,
// when the pass runs (`pass_runs`) and its request asks for one: l3 at the eta
// of the Newton-converged point `pre_center_x`, which is written into `x_buf`
// (the loop's own iterate, still at that point) and evaluated into `eta_buf`.
// A cell the solve did not converge on has no mode to expand about.
template <typename Result, typename ComputeEtaJoint>
inline JointShiftRows joint_newton_shift_rows(
    const Result& result, const JointEtaVarRequest* req, bool pass_runs,
    const std::vector<double>& pre_center_x, ComputeEtaJoint& compute_eta_joint,
    Rcpp::NumericVector& x_buf, std::vector<Rcpp::NumericVector>& eta_buf
) {
  JointShiftRows out;
  if (!pass_runs || !req->shift_oracles) return out;
  if (!result.converged) {
    out.wanted = true;
    out.declined = "not_converged";
    return out;
  }
  for (std::size_t j = 0; j < pre_center_x.size(); j++) x_buf[j] = pre_center_x[j];
  compute_eta_joint(x_buf, eta_buf);
  return joint_shift_rows(*req->shift_oracles, eta_buf);
}

// The variance pass of a joint cell: the per-row predictive variances
// (extract_joint_eta_var, kept on `result` when `req.keep_var`) and, when
// `shift` asks for it, the cell's leading-order mean shift
// delta = (1/2) Sigma A' (l3 * s) off the same factor of the stored precision
// and the same constraint fold, so it is the shift of the cell's own Gaussian:
// one more solve, against g = (1/2) A' (l3 * s). `readable` says whether the
// precision at the mode can be read at all (positive definite, its constraint
// built); the CSC and `cons` are read only then. The shift is formed at
// `pre_center_x`, the point the loadings and l3 were read at, and stored
// through the loop's own centering fold (inner_mean_shift_store).
template <typename Result, typename CenterFn>
inline void joint_cell_variance_pass(
    Result& result, const JointEtaVarRequest& req, const JointShiftRows& shift,
    const std::vector<double>& pre_center_x, bool readable,
    const int* Qp, const int* Qi, const double* Qx, int n_x, int nnz,
    const CellConstraintRows& cons, SparseCholeskySolver& solver,
    Rcpp::NumericVector& work, CenterFn center_fn
) {
  std::string why = shift.declined;
  std::vector<double> delta;
  const bool form = shift.wanted && why.empty();
  if (!req.keep_var && !form) {
    // The variances were asked for only to form a shift this cell declines.
    if (shift.wanted)
      inner_mean_shift_store(result, delta, why, pre_center_x, work, center_fn);
    return;
  }
  RowLoadings loadings;
  req.loadings(pre_center_x.data(), loadings);
  result.eta_var.assign(static_cast<std::size_t>(loadings.n_rows()),
                        std::numeric_limits<double>::quiet_NaN());
  if (readable) {
    JointShiftRhs rhs = [&](const std::vector<double>& var,
                            std::vector<double>& g) {
      why = inner_shift_rhs_rows(loadings, shift.l3, var, n_x, g);
      return why.empty();
    };
    extract_joint_eta_var(Qp, Qi, Qx, n_x, nnz, loadings, cons, solver,
                          result.eta_var, form ? &rhs : nullptr, &delta);
    if (form && why.empty() && delta.empty()) why = "mean_shift_solve_failed";
  } else if (form) {
    why = "hessian_not_pd";
  }
  result.eta_shift.clear();
  if (req.keep_eta_shift && !delta.empty()) {
    // The centering fold leaves eta unchanged, so a_r' delta at the
    // pre-centering point is the row's shift in the presented coordinates too.
    const int N = loadings.n_rows();
    result.eta_shift.assign(static_cast<std::size_t>(N), 0.0);
    for (int r = 0; r < N; r++) {
      double s = 0.0;
      for (std::size_t e = loadings.off[r]; e < loadings.off[r + 1]; e++)
        s += loadings.w[e] * delta[loadings.idx[e]];
      result.eta_shift[r] = s;
    }
  }
  if (shift.wanted)
    inner_mean_shift_store(result, delta, why, pre_center_x, work, center_fn);
  if (!req.keep_var) result.eta_var.clear();
}

} // namespace tulpa

#endif // TULPA_INNER_LAPLACE_SKEW_H
