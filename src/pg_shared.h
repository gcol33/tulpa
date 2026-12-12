// pg_shared.h
// Shared helpers for Pólya-Gamma Gibbs samplers

#ifndef TULPA_PG_SHARED_H
#define TULPA_PG_SHARED_H

#include <Rcpp.h>
#include "tulpa_stop.h"
#include <cmath>
#include <algorithm>
#include <utility>
#include <vector>

#include "pg_binomial.h"   // update_beta, update_re
#include "draw_schedule.h"
#include "pg_rng.h"        // rpg_int, rpg_real
#include "linalg_fast.h"   // shared small-dense Cholesky / NNGP solve core
#include "device_dense.h"
#include "omp_threads.h"   // tulpa_omp_team_size_req, tulpa_parallel_for
#include "pc_prior.h"      // tulpa::log_prior_sigma2_pc
#include "slice_univariate.h"
#include "tulpa/cov_kernel.h"  // cov_value: the one kernel per cov_type code
#include "glmm_family_elt.h"     // glmm_elt: the one GLMM family density

#ifdef _OPENMP
#include <omp.h>
#endif

namespace tulpa {

// ============================================================================
// Input validation
//
// Rcpp's vector and matrix subscripts are unchecked, so every R-supplied index
// is validated once at kernel entry and used raw in the sweeps.
// ============================================================================

// A 1-based R index vector used as an array subscript: `idx` must have length
// `expected_len` and every entry must be a non-NA integer in [1, upper].
inline void pg_check_index(const Rcpp::IntegerVector& idx, int expected_len,
                           int upper, const char* name) {
  if (idx.size() != expected_len) {
    tulpa::stop("`%s` has length %d but must have length %d.",
               {name, static_cast<int>(idx.size()), expected_len});
  }
  if (upper < 1) {
    tulpa::stop("`%s` indexes an empty range (upper bound %d).", {name, upper});
  }
  for (int i = 0; i < expected_len; i++) {
    const int v = idx[i];
    if (Rcpp::IntegerVector::is_na(v) || v < 1 || v > upper) {
      tulpa::stop("`%s[%d]` is %d; must be a 1-based index in [1, %d].",
                 {name, i + 1, v, upper});
    }
  }
}

inline DrawSchedule pg_draw_schedule(int n_iter, int n_warmup, int thin) {
  if (thin < 1) {
    tulpa::stop("`thin` must be >= 1; got %d.", {thin});
  }
  if (n_warmup < 0) {
    tulpa::stop("`n_warmup` must be >= 0; got %d.", {n_warmup});
  }
  if (n_iter < n_warmup) {
    tulpa::stop("`n_iter` (%d) must be >= `n_warmup` (%d).", {n_iter, n_warmup});
  }
  return {n_warmup, thin};
}

// ============================================================================
// Adjacency
//
// Flat CSR form of the 1-based R neighbour list the areal kernels take, built
// and validated once per fit: entry ranges, the `n_neighbors` / `adj_list`
// agreement, and the connected-component labelling the augmented ICAR prior
// (PgIcarPrior) and the component-level block update both read.
// ============================================================================
struct PgAdjacency {
  int n = 0;
  std::vector<int> row_ptr;    // n + 1
  std::vector<int> col_idx;    // 0-based neighbour ids
  std::vector<int> component;  // 0-based component label per unit
  int n_components = 0;

  int degree(int j) const { return row_ptr[j + 1] - row_ptr[j]; }
};

// The neighbour list a kernel walks raw, checked once at entry: `n_neighbors`
// bounds the loop while `adj_list` supplies the entries, so a disagreement
// between them reads past the end of the neighbour vector, and a 1-based entry
// outside [1, n_units] subscripts the field vector out of bounds.
inline void pg_check_adjacency(const Rcpp::List& adj_list,
                               const Rcpp::IntegerVector& n_neighbors,
                               int n_units) {
  if (n_units <= 0) {
    tulpa::stop("`n_spatial_units` must be >= 1; got %d.", {n_units});
  }
  if (adj_list.size() != n_units) {
    tulpa::stop("`adj_list` has %d element(s) but `n_spatial_units` is %d.",
               {static_cast<int>(adj_list.size()), n_units});
  }
  if (n_neighbors.size() != n_units) {
    tulpa::stop("`n_neighbors` has length %d but `n_spatial_units` is %d.",
               {static_cast<int>(n_neighbors.size()), n_units});
  }
  for (int j = 0; j < n_units; j++) {
    Rcpp::IntegerVector nb = adj_list[j];
    const int declared = n_neighbors[j];
    if (Rcpp::IntegerVector::is_na(declared) || declared < 0) {
      tulpa::stop("`n_neighbors[%d]` is %d; must be >= 0.", {j + 1, declared});
    }
    if (nb.size() != declared) {
      tulpa::stop("`adj_list[[%d]]` holds %d neighbour(s) but `n_neighbors[%d]` "
                 "is %d.", {j + 1, static_cast<int>(nb.size()), j + 1, declared});
    }
    for (int k = 0; k < declared; k++) {
      const int v = nb[k];
      if (Rcpp::IntegerVector::is_na(v) || v < 1 || v > n_units) {
        tulpa::stop("`adj_list[[%d]][%d]` is %d; must be a 1-based unit index "
                   "in [1, %d].", {j + 1, k + 1, v, n_units});
      }
    }
  }
}

inline PgAdjacency pg_build_adjacency(const Rcpp::List& adj_list,
                                      const Rcpp::IntegerVector& n_neighbors,
                                      int n_units) {
  pg_check_adjacency(adj_list, n_neighbors, n_units);

  PgAdjacency adj;
  adj.n = n_units;
  adj.row_ptr.assign(n_units + 1, 0);
  for (int j = 0; j < n_units; j++) {
    adj.row_ptr[j + 1] = adj.row_ptr[j] + n_neighbors[j];
  }

  adj.col_idx.resize(adj.row_ptr[n_units]);
  for (int j = 0; j < n_units; j++) {
    Rcpp::IntegerVector nb = adj_list[j];
    const int base = adj.row_ptr[j];
    for (int k = 0; k < nb.size(); k++) {
      adj.col_idx[base + k] = nb[k] - 1;
    }
  }

  // Connected components by depth-first traversal on the CSR form.
  adj.component.assign(n_units, -1);
  std::vector<int> stack;
  for (int s0 = 0; s0 < n_units; s0++) {
    if (adj.component[s0] >= 0) continue;
    adj.component[s0] = adj.n_components;
    stack.clear();
    stack.push_back(s0);
    while (!stack.empty()) {
      const int s = stack.back();
      stack.pop_back();
      for (int e = adj.row_ptr[s]; e < adj.row_ptr[s + 1]; e++) {
        const int t = adj.col_idx[e];
        if (adj.component[t] < 0) {
          adj.component[t] = adj.n_components;
          stack.push_back(t);
        }
      }
    }
    adj.n_components++;
  }
  return adj;
}

// ============================================================================
// Polya-Gamma sufficient statistics
//
// The data precision and precision-weighted residual of a group-level effect's
// Gaussian full conditional. `group` maps observation i to a 1-based group; a
// null pointer maps observation i to group i (the continuous-field kernels,
// which carry one observation per location).
// ============================================================================
inline void pg_accumulate_stats(int N, const int* group, int n_groups,
                                const double* omega, const double* kappa,
                                const double* offset,
                                double* sum_omega, double* sum_resid) {
  std::fill(sum_omega, sum_omega + n_groups, 0.0);
  std::fill(sum_resid, sum_resid + n_groups, 0.0);
  for (int i = 0; i < N; i++) {
    const int g = group ? (group[i] - 1) : i;
    if (g < 0 || g >= n_groups) continue;
    sum_omega[g] += omega[i];
    sum_resid[g] += kappa[i] - omega[i] * offset[i];
  }
}

// ============================================================================
// Intercept detection
//
// Centring a latent effect and adding the removed level to beta[0] shifts eta
// by level * X(i, 0), so the move leaves eta unchanged -- and the sampler's
// target unchanged -- only when the first column of X is an all-ones intercept.
// A design with no columns at all makes the beta[0] write itself out of bounds.
// ============================================================================
inline bool pg_has_intercept(const Rcpp::NumericMatrix& X) {
  if (X.ncol() < 1) return false;
  for (int i = 0; i < X.nrow(); i++) {
    if (X(i, 0) != 1.0) return false;
  }
  return true;
}

inline void pg_require_intercept(bool has_intercept, const char* what) {
  if (!has_intercept) {
    tulpa::stop("The %s Gibbs sampler centres its latent effects and absorbs "
               "the removed level into the intercept, which leaves eta "
               "unchanged only when the first column of `X` is an all-ones "
               "intercept. Supply a design with an intercept column.", {what});
  }
}

inline void pg_require_intercept(const Rcpp::NumericMatrix& X,
                                 const char* what) {
  pg_require_intercept(pg_has_intercept(X), what);
}

// ============================================================================
// Restricted spatial regression: the projector both RSR kernels are handed
// ============================================================================

// `P_perp = I - P_X`, flattened row-major. It must be symmetric, because the
// buffer is read in both orientations, and idempotent up to the tolerance a
// projector formed from a QR is.
//
// `require_constant` additionally asks that it annihilate the constant vector,
// which is what makes an INTRINSIC field's level free: the areal kernel's ICAR
// prior carries no precision on that direction, so the field level has to be
// outside the likelihood for the draw to be proper. A proper field (an NNGP
// one) identifies its own level from its prior, so the requirement does not
// apply there -- a restricted design without an intercept is then a choice the
// caller is entitled to make, not an under-determined model.
inline void pg_check_rsr_projector(const Rcpp::NumericVector& P, int J,
                                   bool require_constant) {
  if (P.size() != static_cast<R_xlen_t>(J) * J) {
    tulpa::stop("`rsr_projection` has %d element(s) but must have %d "
               "(a %d x %d matrix).", {static_cast<int>(P.size()), J * J, J, J});
  }
  double max_asym = 0.0;
  for (int a = 0; a < J; a++) {
    for (int b = a + 1; b < J; b++) {
      max_asym = std::max(max_asym,
          std::abs(P[static_cast<size_t>(a) * J + b] -
                   P[static_cast<size_t>(b) * J + a]));
    }
  }
  if (max_asym > 1e-8) {
    tulpa::stop("`rsr_projection` is not symmetric (largest asymmetry %g); an "
               "orthogonal projector must be.", {max_asym});
  }
  if (!require_constant) return;
  double max_row = 0.0;
  for (int a = 0; a < J; a++) {
    double s = 0.0;
    for (int b = 0; b < J; b++) s += P[static_cast<size_t>(a) * J + b];
    max_row = std::max(max_row, std::abs(s));
  }
  if (max_row > 1e-8) {
    tulpa::stop("`rsr_projection` does not annihilate the constant vector "
               "(largest row sum %g). Orthogonalise the field against a design "
               "that includes an intercept.", {max_row});
  }
}

// out = P x for the row-major J x J projector P: the restricted field eta
// reads, given the raw field.
inline void pg_apply_projector(const double* P, int J, const double* x,
                               double* out) {
  for (int s = 0; s < J; s++) {
    const size_t rs = static_cast<size_t>(s) * J;
    double v = 0.0;
    for (int k = 0; k < J; k++) v += P[rs + k] * x[k];
    out[s] = v;
  }
}

// ============================================================================
// Sequential NNGP topology and regression weights
// ============================================================================

// Geometry-only NNGP bookkeeping, built once per fit: the ordered-position to
// original-location map, each position's parent set in original-location ids,
// and the transpose of that map -- for each position i, the positions j that
// carry i in their parent set, with the slot i occupies there. The full
// conditional of w_i picks up its own factor AND every factor in which it is a
// parent, so the child lists are what make the sweep the full conditional.
struct PgNngpTopology {
  int n = 0, nn = 0;
  std::vector<int> orig;         // n
  std::vector<int> cnt;          // n: parent count
  std::vector<int> parent_pos;   // n * nn: parent ordered positions
  std::vector<int> parent_orig;  // n * nn: parent original-location ids
  std::vector<int> child_ptr;    // n + 1
  std::vector<int> child_pos;    // ordered position of the child
  std::vector<int> child_slot;   // slot of the parent inside that child
};

inline PgNngpTopology pg_nngp_topology(const Rcpp::IntegerMatrix& nn_idx,
                                       const Rcpp::NumericMatrix& nn_dist,
                                       const Rcpp::IntegerVector& nn_order,
                                       int n_spatial, int nn) {
  if (n_spatial <= 0) tulpa::stop("`n_spatial` must be >= 1; got %d.", {n_spatial});
  if (nn < 0) tulpa::stop("`nn` must be >= 0; got %d.", {nn});
  if (nn_idx.nrow() != n_spatial || nn_idx.ncol() < nn) {
    tulpa::stop("`nn_idx` is %dx%d but must be %dx%d.",
               {static_cast<int>(nn_idx.nrow()), static_cast<int>(nn_idx.ncol()),
               n_spatial, nn});
  }
  if (nn_dist.nrow() != n_spatial || nn_dist.ncol() < nn) {
    tulpa::stop("`nn_dist` is %dx%d but must be %dx%d.",
               {static_cast<int>(nn_dist.nrow()), static_cast<int>(nn_dist.ncol()),
               n_spatial, nn});
  }
  if (nn_order.size() != n_spatial) {
    tulpa::stop("`nn_order` has length %d but must have length %d.",
               {static_cast<int>(nn_order.size()), n_spatial});
  }

  PgNngpTopology top;
  top.n = n_spatial;
  top.nn = nn;
  top.orig.resize(n_spatial);
  top.cnt.assign(n_spatial, 0);
  top.parent_pos.assign(static_cast<size_t>(n_spatial) * nn, -1);
  top.parent_orig.assign(static_cast<size_t>(n_spatial) * nn, -1);

  std::vector<int> seen(n_spatial, -1);
  for (int i = 0; i < n_spatial; i++) {
    const int o = nn_order[i];
    if (Rcpp::IntegerVector::is_na(o) || o < 0 || o >= n_spatial) {
      tulpa::stop("`nn_order[%d]` is %d; must be a 0-based location index in "
                 "[0, %d].", {i + 1, o, n_spatial - 1});
    }
    if (seen[o] != -1) tulpa::stop("NNGP location order must be a permutation.");
    seen[o] = i;
    top.orig[i] = o;
  }

  std::fill(seen.begin(), seen.end(), -1);
  int n_child = 0;
  for (int i = 0; i < n_spatial; i++) {
    for (int t = 0; t < nn; t++) {
      const int pos1 = nn_idx(i, t);
      if (Rcpp::IntegerVector::is_na(pos1) || pos1 <= 0) continue;
      if (top.cnt[i] != t || !std::isfinite(nn_dist(i, t)) || nn_dist(i, t) < 0) {
        tulpa::stop("NNGP parents must precede empty slots and have finite non-negative distances.");
      }
      if (pos1 > n_spatial) {
        tulpa::stop("`nn_idx[%d, %d]` is %d; must be a 1-based ordered position "
                   "in [1, %d].", {i + 1, t + 1, pos1, n_spatial});
      }
      const int pos = pos1 - 1;
      if (pos >= i || seen[pos] == i) {
        tulpa::stop("NNGP parents must be distinct locations preceding the child.");
      }
      seen[pos] = i;
      top.parent_pos[static_cast<size_t>(i) * nn + t] = pos;
      top.parent_orig[static_cast<size_t>(i) * nn + t] = top.orig[pos];
      top.cnt[i]++;
      n_child++;
    }
  }

  top.child_ptr.assign(n_spatial + 1, 0);
  for (int i = 0; i < n_spatial; i++) {
    for (int t = 0; t < top.cnt[i]; t++) {
      top.child_ptr[top.parent_pos[static_cast<size_t>(i) * nn + t] + 1]++;
    }
  }
  for (int i = 0; i < n_spatial; i++) top.child_ptr[i + 1] += top.child_ptr[i];
  top.child_pos.resize(n_child);
  top.child_slot.resize(n_child);
  std::vector<int> fill(top.child_ptr.begin(), top.child_ptr.end() - 1);
  for (int i = 0; i < n_spatial; i++) {
    for (int t = 0; t < top.cnt[i]; t++) {
      const int par = top.parent_pos[static_cast<size_t>(i) * nn + t];
      const int slot = fill[par]++;
      top.child_pos[slot] = i;
      top.child_slot[slot] = t;
    }
  }
  return top;
}

// Kriging weights B_i (on the parent set) and conditional variance F_i of the
// sequential NNGP factor, at unit marginal variance. B is scale-free and F
// scales linearly in sigma2, so one pass serves the field sweep, the sigma2
// conditional and the phi proposal.
struct PgNngpFactors {
  std::vector<double> B;  // n * nn
  std::vector<double> F;  // n
};

inline void pg_nngp_factors(double phi_gp, int cov_type,
                            const Rcpp::NumericMatrix& coords,
                            const Rcpp::NumericMatrix& nn_dist,
                            const PgNngpTopology& top,
                            PgNngpFactors& out) {
  const int n = top.n, nn = top.nn;
  // Unit marginal variance: the sweep scales by sigma2 itself. The nugget
  // the neighbour correlations are factorized with sits on every diagonal
  // entry, a location's own included, so a location conditioned on nothing
  // has variance 1 + nugget and the factors are those of R + nugget I.
  const double own_var = 1.0 + tulpa_linalg::kNngpNugget;
  out.B.assign(static_cast<size_t>(n) * nn, 0.0);
  out.F.assign(n, own_var);

  auto compute_cov = [phi_gp, cov_type](double d) {
    if (d < 1e-10) return 1.0;
    return cov_value(d, 1.0, phi_gp, static_cast<CovType>(cov_type));
  };

  std::vector<double> c_vec, C_mat, L, zeros;
  for (int i = 0; i < n; i++) {
    const int m = top.cnt[i];
    if (m == 0) {
      out.F[i] = own_var;
      continue;
    }
    c_vec.assign(m, 0.0);
    C_mat.assign(static_cast<size_t>(m) * m, 0.0);
    for (int j = 0; j < m; j++) c_vec[j] = compute_cov(nn_dist(i, j));
    for (int j1 = 0; j1 < m; j1++) {
      const int o1 = top.parent_orig[static_cast<size_t>(i) * nn + j1];
      C_mat[static_cast<size_t>(j1) * m + j1] = 1.0;
      for (int j2 = j1 + 1; j2 < m; j2++) {
        const int o2 = top.parent_orig[static_cast<size_t>(i) * nn + j2];
        const double v = compute_cov(tulpa_linalg::coords_dist(coords, o1, o2));
        C_mat[static_cast<size_t>(j1) * m + j2] = v;
        C_mat[static_cast<size_t>(j2) * m + j1] = v;
      }
    }
    L.assign(static_cast<size_t>(m) * m, 0.0);
    if (!tulpa_linalg::chol_factor_lower<tulpa_linalg::TriLayout::RowMajor>(
            C_mat.data(), L.data(), m, m, tulpa_linalg::kNngpNugget)) {
      // Neighbour correlation not positive definite: condition this location
      // on nothing rather than krige it against an unusable factor. Its B row
      // stays zero and its conditional variance is the marginal.
      out.F[i] = own_var;
      continue;
    }
    zeros.assign(m, 0.0);
    double cm = 0.0, cv = 1.0;
    tulpa_linalg::nngp_moments_from_chol<tulpa_linalg::TriLayout::RowMajor>(
        L.data(), m, m, c_vec.data(), zeros.data(), own_var,
        tulpa_linalg::kNngpVarFloor, cm, cv,
        out.B.data() + static_cast<size_t>(i) * nn);
    out.F[i] = cv;
  }
}

// Conditional mean of the sequential NNGP factor of ordered position i.
inline double pg_nngp_parent_mean(const PgNngpTopology& top,
                                  const PgNngpFactors& fac,
                                  const std::vector<double>& w, int i) {
  double m = 0.0;
  const size_t base = static_cast<size_t>(i) * top.nn;
  for (int t = 0; t < top.cnt[i]; t++) {
    m += fac.B[base + t] * w[top.parent_orig[base + t]];
  }
  return m;
}

// Precision and precision-weighted mean of the NNGP PRIOR's full conditional of
// ordered position i, given every other value of the field.
//
// The joint density factorizes over the ordering as
//   p(w) = prod_i N(w_i | B_i' w_{N(i)}, sigma2 F_i),
// so the conditional of w_i picks up its own factor AND every factor j for
// which i is a parent. The child terms are what make this the FULL conditional
// rather than the parent-only one: each contributes B_j[t]^2 / (sigma2 F_j) to
// the precision and B_j[t] (w_j - sum_{t' != t} B_j[t'] w_{N(j),t'}) /
// (sigma2 F_j) to the mean numerator. Under a nearest-neighbour ordering most
// of the field is a parent of something, so omitting them leaves the field
// under-constrained and the sweep's invariant distribution is not the NNGP
// posterior.
//
// The pair returned is exactly row i of Lambda = (I - A)' D^-1 (I - A): `prec`
// is Lambda_ii and `mean_num` is -sum_{j != i} Lambda_ij w_j.
struct PgNngpCond {
  double prec = 0.0;
  double mean_num = 0.0;
};

inline PgNngpCond pg_nngp_field_conditional(const PgNngpTopology& top,
                                            const PgNngpFactors& fac,
                                            const std::vector<double>& w,
                                            double sigma2, int i) {
  const int nn = top.nn;
  PgNngpCond out;

  out.prec     = 1.0 / (sigma2 * fac.F[i]);
  out.mean_num = out.prec * pg_nngp_parent_mean(top, fac, w, i);

  for (int e = top.child_ptr[i]; e < top.child_ptr[i + 1]; e++) {
    const int j = top.child_pos[e];
    const int t = top.child_slot[e];
    const size_t jb = static_cast<size_t>(j) * nn;
    const double b = fac.B[jb + t];
    const double prec_j = 1.0 / (sigma2 * fac.F[j]);
    double resid = w[top.orig[j]];
    for (int t2 = 0; t2 < top.cnt[j]; t2++) {
      if (t2 == t) continue;
      resid -= fac.B[jb + t2] * w[top.parent_orig[jb + t2]];
    }
    out.prec     += b * b * prec_j;
    out.mean_num += b * resid * prec_j;
  }
  return out;
}

// Standardized quadratic form sum_i (w_i - m_i)^2 / F_i of the NNGP joint
// density at unit marginal variance.
inline double pg_nngp_quadform(const PgNngpTopology& top,
                               const PgNngpFactors& fac,
                               const std::vector<double>& w) {
  double q = 0.0;
  for (int i = 0; i < top.n; i++) {
    const double r = w[top.orig[i]] - pg_nngp_parent_mean(top, fac, w, i);
    q += r * r / fac.F[i];
  }
  return q;
}

// One NNGP scale: the field, its marginal variance and its range, together
// with the topology and the per-sweep factor scratch.
struct PgNngpScale {
  std::vector<double> w;
  double sigma2 = 1.0;
  double phi = 1.0;
  PgNngpTopology top;
  PgNngpFactors fac, fac_prop;
};

// ============================================================================
// Scale priors
//
// Half-Cauchy(0, scale) on a standard deviation, sampled through Gelman
// (2006)'s auxiliary-variable scale mixture:
//   sigma^2 | a  ~ InvGamma((rank + 1)/2, ss/2 + 1/a)
//   a | sigma^2  ~ InvGamma(1, 1/scale^2 + 1/sigma^2)
// Taking the mixture is what makes the prior a half-Cauchy; holding `a` fixed
// at scale^2 collapses it to InvGamma(1/2, scale^2/2), which has no Cauchy
// tail. `rank` is the number of independent quadratic terms in `ss` -- the
// number of effects for an iid block, the GMRF rank for a structured arm.
// ============================================================================
struct PgScaleState {
  double sigma = 1.0;
  double aux = 1.0;
};

inline PgScaleState pg_scale_state_init(double scale) {
  PgScaleState st;
  st.sigma = 1.0;
  // Any positive start serves: the prior InvGamma(1/2, 1/scale^2) on `a` has
  // no mean, and the first update draws `a` from its full conditional.
  st.aux = 2.0 * scale * scale;
  return st;
}

inline void pg_update_scale_halfcauchy(double ss, int rank, double scale,
                                       PgScaleState& st) {
  if (rank <= 0) return;
  const double shape = (rank + 1.0) / 2.0;
  const double rate = 0.5 * ss + 1.0 / st.aux;
  const double sigma_sq = 1.0 / R::rgamma(shape, 1.0 / rate);
  if (!std::isfinite(sigma_sq) || sigma_sq <= 0.0) return;
  st.sigma = std::sqrt(sigma_sq);
  const double rate_aux = 1.0 / (scale * scale) + 1.0 / sigma_sq;
  st.aux = 1.0 / R::rgamma(1.0, 1.0 / rate_aux);
}

inline void pg_update_scale_halfcauchy(const Rcpp::NumericVector& effects,
                                       double scale, PgScaleState& st) {
  double ss = 0.0;
  for (int j = 0; j < effects.size(); j++) ss += effects[j] * effects[j];
  pg_update_scale_halfcauchy(ss, static_cast<int>(effects.size()), scale, st);
}

// Penalized-complexity prior on a marginal standard deviation (Simpson et al.
// 2017): sigma ~ Exponential(lambda) with lambda = -log(alpha) / U, so
// P(sigma > U) = alpha. Returns the log density of sigma2 = sigma^2 including
// the change-of-variables Jacobian.
inline void pg_check_pc_prior(double U, double alpha, const char* name) {
  if (pc_anchors_valid(U, alpha)) return;
  if (!std::isfinite(U) || !(U > 0.0)) {
    tulpa::stop("`prior_sigma_%s_U` must be > 0; got %g.", {name, U});
  }
  if (!(alpha > 0.0 && alpha < 1.0)) {
    tulpa::stop("`prior_sigma_%s_alpha` is the tail probability P(sigma > U) "
               "and must lie in (0, 1); got %g.", {name, alpha});
  }
}

inline double pg_log_prior_sigma2_pc(double sigma2, double U, double alpha) {
  if (!(sigma2 > 0.0)) return R_NegInf;
  return log_prior_sigma2_pc<double>(sigma2, U, alpha);
}

// Full conditional of a Gaussian field's SD with an exponential PC prior,
// on log(sigma): (1-rank) log(sigma) - quad/(2 sigma^2) - lambda sigma.
inline void pg_update_scale_pc(double quad, int rank, double U, double alpha,
                                double& sigma) {
  auto log_density = [&](double x) {
    return log_prior_log_sigma_pc<double>(x, U, alpha) - rank * x -
        0.5 * quad * std::exp(-2.0 * x);
  };
  auto uniform = []() { return R::runif(0.0, 1.0); };
  sigma = std::exp(slice_univariate(std::log(sigma), log_density, uniform));
}

inline double pg_temporal_rho_log_prior(double rho, double a, double b) {
  if (!(rho > -1.0 && rho < 1.0)) return R_NegInf;
  return R::dbeta(0.5 * (rho + 1.0), a, b, 1) - std::log(2.0);
}

// ============================================================================
// Log joint density of a Polya-Gamma sampler's target
//
// What a kernel records per retained draw as `log_prob`: the log density of
// the model whose full conditionals its update steps sample, at the retained
// state and on the scale each quantity is sampled on (a standard deviation, a
// precision, a variance). The Polya-Gamma weights and the half-Cauchy
// auxiliary variables are marginalized out, which is what their augmentations
// were built to leave. Normalizing constants are kept, except an intrinsic
// field's pseudo-determinant, which carries no hyperparameter.
// ============================================================================

inline constexpr double PG_LOG_2PI = 1.8378770664093454835606594728112;

inline double pg_log_normal_iid(const double* x, int n, double sd) {
  if (n <= 0) return 0.0;
  if (!(sd > 0.0)) return R_NegInf;
  double ss = 0.0;
  for (int j = 0; j < n; j++) ss += x[j] * x[j];
  return -0.5 * n * PG_LOG_2PI - n * std::log(sd) - 0.5 * ss / (sd * sd);
}

// Half-Cauchy(0, scale) on sigma > 0: the prior pg_update_scale_halfcauchy's
// scale mixture marginalizes to.
inline double pg_log_halfcauchy(double sigma, double scale) {
  if (!(sigma > 0.0)) return R_NegInf;
  const double z = sigma / scale;
  return std::log(2.0) - std::log(M_PI * scale) - std::log1p(z * z);
}

// Half-normal N+(0, scale^2) on sigma > 0.
inline double pg_log_halfnormal(double sigma, double scale) {
  if (!(sigma > 0.0)) return R_NegInf;
  return std::log(2.0) + R::dnorm(sigma, 0.0, scale, 1);
}

// Gamma(shape, rate) on x > 0.
inline double pg_log_gamma(double x, double shape, double rate) {
  if (!(x > 0.0)) return R_NegInf;
  return R::dgamma(x, shape, 1.0 / rate, 1);
}

// A Gaussian field of precision tau * Q0 with rank(Q0) = rank, given its
// quadratic form quad = x' Q0 x.
inline double pg_log_gmrf(double quad, int rank, double tau) {
  if (!(tau > 0.0)) return R_NegInf;
  return 0.5 * rank * (std::log(tau) - PG_LOG_2PI) - 0.5 * tau * quad;
}

// phi' Q phi for the ICAR precision Q = diag(degree) - A.
inline double pg_icar_quad_form(const double* phi, const PgAdjacency& adj) {
  double quad_form = 0.0;
  for (int i = 0; i < adj.n; i++) {
    quad_form += adj.degree(i) * phi[i] * phi[i];
    for (int e = adj.row_ptr[i]; e < adj.row_ptr[i + 1]; e++) {
      const int j = adj.col_idx[e];
      if (j > i) quad_form -= 2.0 * phi[i] * phi[j];
    }
  }
  return quad_form;
}

// ============================================================================
// The intrinsic areal prior every Polya-Gamma kernel samples
//
// The engine's ICAR / BYM2 structured prior is s diag(w) Q_aug with
// Q_aug = Q + sum_c 1_c 1_c' / J_c (tulpa/sum_to_zero.h), the field centred on
// its way into eta: each component's constant direction -- an island's whole
// value -- carries the field's own precision. These kernels centre the field
// and absorb its mean into the intercept instead, which is a map onto a
// representative only while the prior is invariant to a shift of the whole
// field (PgInterceptLevel). The marginal of the centred field under
// s diag(w) Q_aug is that invariant form,
//
//   Qt = diag(w) Q_aug - w w' / W,   W = sum_i w_i,
//
// the Schur complement of the constant direction, since diag(w) Q_aug 1 = w.
// Qt 1 = 0, Qt equals diag(w) Q_aug on the sum-to-zero subspace, and its rank
// is J - 1. On a connected unweighted graph it is Q itself and the
// augmentation terms below are skipped (gcol33/tulpa#963).
//
// `w` is the per-node precision multiplier, constant within a component (the
// BYM2 per-component scaling, gcol33/tulpa#902); nullptr is w = 1.
// ============================================================================
struct PgIcarPrior {
  const PgAdjacency& adj;
  const double* w;
  bool augmented;              // more than one component
  double W;                    // sum_i w_i
  std::vector<int> comp_size;  // nodes per component

  explicit PgIcarPrior(const PgAdjacency& a, const double* node_prec = nullptr)
    : adj(a), w(node_prec), augmented(a.n_components > 1), W(0.0),
      comp_size(a.n_components, 0) {
    for (int j = 0; j < adj.n; j++) {
      comp_size[adj.component[j]]++;
      W += weight(j);
    }
  }

  double weight(int j) const { return w ? w[j] : 1.0; }

  int rank() const { return adj.n > 0 ? adj.n - 1 : 0; }

  // Per-component sums S_c and the weighted total sum_i w_i x_i.
  void sums(const double* x, std::vector<double>& comp_sum,
            double& wsum) const {
    comp_sum.assign(adj.n_components, 0.0);
    wsum = 0.0;
    for (int j = 0; j < adj.n; j++) {
      comp_sum[adj.component[j]] += x[j];
      wsum += weight(j) * x[j];
    }
  }

  // x' Qt x.
  double quad(const double* x) const {
    double q = 0.0;
    if (!w) {
      q = pg_icar_quad_form(x, adj);
    } else {
      for (int i = 0; i < adj.n; i++) {
        double qi = adj.degree(i) * x[i] * x[i];
        for (int e = adj.row_ptr[i]; e < adj.row_ptr[i + 1]; e++) {
          const int j = adj.col_idx[e];
          if (j > i) qi -= 2.0 * x[i] * x[j];
        }
        q += w[i] * qi;
      }
    }
    if (augmented) {
      std::vector<double> comp_sum;
      double wsum = 0.0;
      sums(x, comp_sum, wsum);
      std::vector<double> wc(adj.n_components, 1.0);
      for (int j = 0; j < adj.n; j++) wc[adj.component[j]] = weight(j);
      for (int c = 0; c < adj.n_components; c++) {
        q += wc[c] * comp_sum[c] * comp_sum[c] / comp_size[c];
      }
      q -= wsum * wsum / W;
    }
    return q;
  }

  // Adds s Qt to the row-major J x J matrix M.
  void add_dense(double* M, double s) const {
    const int J = adj.n;
    for (int a = 0; a < J; a++) {
      const size_t ra = static_cast<size_t>(a) * J;
      M[ra + a] += s * (weight(a) * adj.degree(a));
      for (int e = adj.row_ptr[a]; e < adj.row_ptr[a + 1]; e++) {
        M[ra + adj.col_idx[e]] -= s * weight(a);
      }
    }
    if (!augmented) return;
    for (int a = 0; a < J; a++) {
      const size_t ra = static_cast<size_t>(a) * J;
      const int ca = adj.component[a];
      for (int b = 0; b < J; b++) {
        double v = -weight(a) * weight(b) / W;
        if (adj.component[b] == ca) v += weight(a) / comp_size[ca];
        M[ra + b] += s * v;
      }
    }
  }
};

// The running sums a single-site sweep over Qt reads: site j's conditional
// couples it to its component and to the whole field through the augmentation,
// so the sweep carries S_c and sum_i w_i x_i rather than re-summing per site.
struct PgIcarSweep {
  const PgIcarPrior& P;
  std::vector<double> comp_sum;
  double wsum;

  PgIcarSweep(const PgIcarPrior& prior, const double* x)
    : P(prior), wsum(0.0) {
    if (P.augmented) P.sums(x, comp_sum, wsum);
  }

  // Site j's prior factor at scale s: precision s Qt_jj and the
  // precision-weighted mean -s sum_{i != j} Qt_ji x_i, given its neighbour sum
  // and its current value.
  void site(int j, double x_old, double nb_sum, double s, double& prec,
            double& num) const {
    const double wj = P.weight(j);
    const int n_j = P.adj.degree(j);
    if (!P.augmented) {
      prec = s * (wj * n_j);
      num = s * (wj * nb_sum);
      return;
    }
    const int c = P.adj.component[j];
    const double inv_jc = 1.0 / P.comp_size[c];
    prec = s * (wj * n_j + wj * inv_jc - wj * wj / P.W);
    num = s * (wj * nb_sum - wj * inv_jc * (comp_sum[c] - x_old) +
               wj / P.W * (wsum - wj * x_old));
  }

  void moved(int j, double x_old, double x_new) {
    if (!P.augmented) return;
    comp_sum[P.adj.component[j]] += x_new - x_old;
    wsum += P.weight(j) * (x_new - x_old);
  }
};

// The intrinsic areal field's log density at scale s, rank J - 1. The
// 0.5 sum_i log w_i of a weighted prior is constant in every sampled
// parameter and is left out, as the ModelData sampler leaves it out.
inline double pg_log_icar(const double* phi, const PgIcarPrior& prior,
                          double s) {
  return pg_log_gmrf(prior.quad(phi), prior.rank(), s);
}

// The PC prior on an NNGP scale's range phi (Fuglstad et al. 2019, pc_prior.h):
// P(phi < U) = alpha in the dimension `dim` the locations span. Every kernel
// reads distance as exp(-d / phi), so the density applies to phi itself. It is
// the prior the exact sampler and the nested-Laplace blocks place on the same
// field, anchored by the R dispatch on the same coordinates.
struct PgRangePrior {
  double U = 1.0;
  double alpha = 0.5;
  double dim = 2.0;

  double log_density(double phi) const {
    if (!(phi > 0.0) || !std::isfinite(phi)) return R_NegInf;
    return log_prior_range_pc_d_at_log(std::log(phi), U, alpha, dim);
  }
};

inline PgRangePrior pg_range_prior(double U, double alpha, double dim,
                                   const char* name) {
  if (!std::isfinite(U) || !(U > 0.0)) {
    tulpa::stop("`prior_phi_%s_U` must be > 0; got %g.", {name, U});
  }
  if (!(alpha > 0.0 && alpha < 1.0)) {
    tulpa::stop("`prior_phi_%s_alpha` is the tail probability P(phi < U) and "
                "must lie in (0, 1); got %g.", {name, alpha});
  }
  if (!std::isfinite(dim) || !(dim >= 1.0)) {
    tulpa::stop("`prior_range_dim` must be a finite dimension >= 1; got %g.",
                {dim});
  }
  PgRangePrior p;
  p.U = U;
  p.alpha = alpha;
  p.dim = dim;
  return p;
}

// The range's prior tail for the moment-existence rule: the PC density falls
// as phi^(-1 - dim/2), on an unbounded support.
inline Rcpp::List pg_range_moment_model(const PgRangePrior& prior) {
  return Rcpp::List::create(
    Rcpp::Named("prior_power") = 0.5 * prior.dim,
    Rcpp::Named("field") = "nngp",
    Rcpp::Named("fixed") = false,
    Rcpp::Named("bounded") = false);
}

// The NNGP joint density of a scale's field at its (sigma2, phi), the PC prior
// on sigma2 (on the variance, the scale it is sampled on) and the PC prior on
// phi. Reads `sc.fac`, which pg_nngp_scale_update leaves at the current phi.
inline double pg_log_nngp_scale(const PgNngpScale& sc, double prior_sigma_U,
                                double prior_sigma_alpha,
                                const PgRangePrior& range_prior) {
  if (!(sc.sigma2 > 0.0)) return R_NegInf;
  double lp = 0.0;
  for (int i = 0; i < sc.top.n; i++) {
    const double v = sc.sigma2 * sc.fac.F[i];
    const double r = sc.w[sc.top.orig[i]] - pg_nngp_parent_mean(sc.top, sc.fac, sc.w, i);
    lp += -0.5 * (PG_LOG_2PI + std::log(v)) - 0.5 * r * r / v;
  }
  return lp + pg_log_prior_sigma2_pc(sc.sigma2, prior_sigma_U, prior_sigma_alpha) +
         range_prior.log_density(sc.phi);
}

// ============================================================================
// The level a PROPER field shares with the intercept
//
// With an all-ones intercept column, beta0 -> beta0 + c together with
// x -> x - c 1 leaves eta unchanged. A proper prior on x (an iid block, an NNGP
// field) and the intercept's N(0, sd^2) both score that move, so the direction
// is held by the priors alone and is weakly identified when the field is
// diffuse. The update along it is the Gibbs step for beta0 in the coordinates
// (beta0, u = x + beta0 1): u is held and beta0 drawn from its full
// conditional, a linear change of variables with unit Jacobian. The likelihood
// does not depend on c, and both priors are Gaussian in c, so the conditional is
// Gaussian:
//
//   log p(c | .) = const - 0.5 (1 / sd^2 + prec_field) c^2
//                        + (-beta0 / sd^2 + lin_field) c,
//
// where the field prior contributes log p(x - c 1) = const
// - 0.5 prec_field c^2 + lin_field c. Subtracting the field's mean into the
// intercept instead is a projection, not a draw, and leaves no stated target
// invariant (gcol33/tulpa#761). An INTRINSIC field's prior does not see the
// constant direction, so there the level is removed by a map onto a
// representative and the site sweep carries the intercept prior instead
// (PgInterceptLevel below).
// ============================================================================
inline double pg_draw_intercept_level(double beta0, double prior_beta_sd,
                                      double prec_field, double lin_field) {
  const double prec_beta = 1.0 / (prior_beta_sd * prior_beta_sd);
  const double prec = prec_beta + prec_field;
  const double num = -beta0 * prec_beta + lin_field;
  return R::rnorm(num / prec, 1.0 / std::sqrt(prec));
}

// ============================================================================
// The intercept prior an INTRINSIC field's single-site sweep has to see
//
// A kernel that centres an intrinsic field and absorbs its mean into the
// intercept records the sum-to-zero model: the intercept at N(0, sd^2), the
// field's prior on the centred field. In the sampler's own coordinates, with
// eta = b + load * x, that model is the quotient of
//
//   pi_u(b, x) ∝ L(b + load x) p(x) N(b + other + load mean(x); 0, sd^2)
//
// under (b + load c, x - c), which leaves pi_u exactly invariant, so the
// centring is a map onto a representative rather than a move. That holds only
// while every step leaves pi_u invariant, and the site conditional of x_j then
// carries the Gaussian factor through mean(x). With g = load / n and
// base = b + other + g S_{-j} it adds g^2 / sd^2 to the precision and
// -g base / sd^2 to the precision-weighted mean. `other` is the level of any
// further intrinsic arm sharing the intercept. Without the factor the sweep
// gives the level a flat prior (gcol33/tulpa#763).
// ============================================================================
struct PgInterceptLevel {
  double base0;    // b + other
  double g;        // load / n
  double inv_sd2;  // 1 / sd^2
  double sum;      // running sum of the field

  PgInterceptLevel(double beta0, double other, double prior_beta_sd,
                   double load, const double* x, int n)
    : base0(beta0 + other), g(load / n),
      inv_sd2(1.0 / (prior_beta_sd * prior_beta_sd)), sum(0.0) {
    for (int j = 0; j < n; j++) sum += x[j];
  }

  // Add site j's factor to its conditional (precision, precision-weighted
  // mean), at its current value `x_old`.
  void add(double x_old, double& prec, double& mean_num) const {
    const double base = base0 + g * (sum - x_old);
    prec += g * g * inv_sd2;
    mean_num -= g * base * inv_sd2;
  }

  void moved(double x_old, double x_new) { sum += x_new - x_old; }
};

inline double pg_mean(const double* x, int n) {
  double s = 0.0;
  for (int j = 0; j < n; j++) s += x[j];
  return n > 0 ? s / n : 0.0;
}

// The iid N(0, sigma^2) block's terms along the constant direction.
inline void pg_iid_level_terms(const double* x, int n, double sigma,
                               double& prec_field, double& lin_field) {
  const double inv_s2 = 1.0 / (sigma * sigma);
  double sum = 0.0;
  for (int j = 0; j < n; j++) sum += x[j];
  prec_field = n * inv_s2;
  lin_field = sum * inv_s2;
}

// The NNGP field's terms along the constant direction. With the sequential
// residual r_i = w_i - B_i' w_N(i) and e_i = 1 - sum_t B_i[t] its value at the
// constant field, the shifted residual is r_i - c e_i. Reads `sc.fac` at the
// current phi.
inline void pg_nngp_level_terms(const PgNngpScale& sc, double& prec_field,
                                double& lin_field) {
  const int nn = sc.top.nn;
  prec_field = 0.0;
  lin_field = 0.0;
  for (int i = 0; i < sc.top.n; i++) {
    double e = 1.0;
    const size_t base = static_cast<size_t>(i) * nn;
    for (int t = 0; t < sc.top.cnt[i]; t++) e -= sc.fac.B[base + t];
    const double r = sc.w[sc.top.orig[i]] - pg_nngp_parent_mean(sc.top, sc.fac, sc.w, i);
    const double inv_v = 1.0 / (sc.sigma2 * sc.fac.F[i]);
    prec_field += e * e * inv_v;
    lin_field += r * e * inv_v;
  }
}

// Positive Gaussian density exp(linear*x - precision*x^2/2). Robert (1995),
// Proposition 2.3, in physical units: the exponential rate solves
// rate*(rate+linear) = precision. This evaluates the positive tail without
// subtracting its truncation point from a large standardized normal draw.
inline double rtruncnorm_pos(double linear, double precision) {
  const double root_precision = std::sqrt(precision);
  if (linear >= 0.0) {
    const double mean = linear / precision;
    const double sd = 1.0 / root_precision;
    double x;
    do { x = R::rnorm(mean, sd); } while (x <= 0.0);
    return x;
  }
  const double a = -linear;
  const double rate = 0.5 * a + 0.5 * std::hypot(a, 2.0 * root_precision);
  for (;;) {
    const double x = R::rexp(1.0 / rate);
    const double d = root_precision * (x - 1.0 / rate);
    if (std::log(R::unif_rand()) <= -0.5 * d * d) return x;
  }
}

// L' z_star = z for z ~ N(0, I) gives Cov(z_star) = (L L')^{-1}.
inline void pg_draw_from_factor(device::DenseFactor& factor, int n, const double* b,
                                 double* out, const char* what) {
  std::vector<double> mean(n), z(n), z_star(n);
  if (!factor.solve(b, mean.data())) tulpa::stop("The %s conditional mean solve failed.", {what});
  for (int i = 0; i < n; i++) z[i] = R::rnorm(0.0, 1.0);
  if (!factor.solve(z.data(), z_star.data(), 1, device::DenseSystem::LowerTranspose))
    tulpa::stop("The %s conditional draw solve failed.", {what});
  for (int i = 0; i < n; i++) {
    out[i] = mean[i] + z_star[i];
    // A non-finite draw is not a state of the chain: keeping the previous
    // value instead would change the kernel's target without saying so.
    if (!std::isfinite(out[i])) {
      tulpa::stop("The %s draw is not finite (element %d of %d): the Polya-Gamma "
                  "conditional it was drawn from is degenerate.", {what, i + 1, n});
    }
  }
}

// Draw from N(M^{-1} b, M^{-1}) for row-major SPD precision M.
inline void pg_draw_gaussian_precision(double* M_flat, int n, const double* b,
                                       double* out, const char* what,
                                       const char* operation = "dense_precision") {
  auto& factor = device::dense_factor(operation);
  if (!factor.factorize(M_flat, n, true, operation)) {
    const auto status = device::current_policy()->failure();
    if (!status) tulpa::stop(status.message);
    tulpa::stop("The %s full conditional has a %d x %d precision matrix that is "
               "not positive definite.", {what, n, n});
  }
  pg_draw_from_factor(factor, n, b, out, what);
}

inline void pg_draw_projected_gaussian(const double* projector,
    device::BufferIdentity projector_identity, int n, const double* weights,
    const double* residual, const double* prior, double prior_scale, double constant,
    double* out, const char* operation) {
  auto& factor = device::dense_factor(operation);
  std::vector<double> linear(n);
  if (!factor.projected(projector, projector_identity, n, weights, residual, prior, true,
                         prior_scale, constant, linear.data(), operation)) {
    const auto status = device::current_policy()->failure();
    if (!status) tulpa::stop(status.message);
    tulpa::stop("The projected %s precision is not positive definite.", {operation});
  }
  pg_draw_from_factor(factor, n, linear.data(), out, operation);
}


// ============================================================================
// Common scaffolding for PG binomial Gibbs samplers
//
// Bundles state shared by every variant (no-spatial, ICAR, BYM2, RSR, GP,
// multiscale GP, temporal): working vectors, draw matrices for beta/re/sigma_re
// (+ optional eta), and the per-iteration save of those common fields. Per-
// variant storage (spatial, GP hypers, temporal components, etc.) stays in the
// caller.
// ============================================================================
struct PgGibbsCommon {
  int N, p, n_re_groups, n_save;
  bool store_eta;
  // Whether X's first column is an all-ones intercept. Absorbing a removed
  // field level into beta[0] shifts eta by level * X(i, 0), so it leaves eta
  // unchanged only under an intercept column.
  bool has_intercept;
  // Clamped team size for the per-obs regions: the caller's n_threads bounded
  // by OMP_THREAD_LIMIT / max threads / N. Passed as a num_threads(...)
  // clause instead of mutating the process-global OpenMP default.
  int n_threads_team = 1;

  // Current chain state
  Rcpp::NumericVector beta, re;
  PgScaleState sigma_re;

  // Per-observation working vectors
  Rcpp::NumericVector omega, kappa, eta, X_beta, re_contrib, offset;

  // Draws for the always-present fields
  Rcpp::NumericMatrix beta_draws, re_draws;
  Rcpp::NumericVector sigma_re_draws;
  Rcpp::NumericMatrix eta_draws;
  // Log joint density per retained draw; filled only by a kernel whose target
  // is written down.
  Rcpp::NumericVector log_prob_draws;

  PgGibbsCommon(const Rcpp::IntegerVector& y,
                const Rcpp::IntegerVector& n_trials,
                const Rcpp::NumericMatrix& X,
                const Rcpp::IntegerVector& re_group,
                int n_re_groups_,
                int n_save_,
                double prior_sigma_re_scale,
                int n_threads,
                bool store_eta_)
    : N(y.size()), p(X.ncol()), n_re_groups(n_re_groups_), n_save(n_save_),
      store_eta(store_eta_),
      has_intercept(false),
      beta(X.ncol(), 0.0),
      re(n_re_groups_, 0.0),
      sigma_re(pg_scale_state_init(prior_sigma_re_scale)),
      omega(y.size(), 0.5),
      kappa(y.size()),
      eta(y.size()),
      X_beta(y.size()),
      re_contrib(y.size()),
      offset(y.size()),
      beta_draws(n_save_, X.ncol()),
      re_draws(n_save_, n_re_groups_),
      sigma_re_draws(n_save_),
      eta_draws(store_eta_ ? n_save_ : 0, store_eta_ ? y.size() : 0),
      log_prob_draws(n_save_)
  {
    if (N < 1) tulpa::stop("`y` is empty.");
    if (n_trials.size() != N) {
      tulpa::stop("`n` has length %d but `y` has length %d.",
                 {static_cast<int>(n_trials.size()), N});
    }
    if (X.nrow() != N) {
      tulpa::stop("`X` has %d row(s) but `y` has length %d.",
                 {static_cast<int>(X.nrow()), N});
    }
    if (n_re_groups < 0) {
      tulpa::stop("`n_re_groups` must be >= 0; got %d.", {n_re_groups});
    }
    if (n_re_groups > 0) pg_check_index(re_group, N, n_re_groups, "re_group");

    has_intercept = pg_has_intercept(X);

    n_threads_team = tulpa_omp_team_size_req(n_threads, N);
    for (int i = 0; i < N; i++) {
      const int ni = n_trials[i];
      if (Rcpp::IntegerVector::is_na(ni) || ni < 0) {
        tulpa::stop("`n[%d]` is %d; must be a non-negative trial count.",
                   {i + 1, ni});
      }
      const int yi = y[i];
      if (Rcpp::IntegerVector::is_na(yi) || yi < 0 || yi > ni) {
        tulpa::stop("`y[%d]` is %d; must be a success count in [0, n[%d] = %d].",
                   {i + 1, yi, i + 1, ni});
      }
      kappa[i] = static_cast<double>(y[i]) - 0.5 * static_cast<double>(ni);
    }
  }

  void core_step(const Rcpp::NumericVector& spatial_contrib,
                 const Rcpp::IntegerVector& n_trials, const Rcpp::NumericMatrix& X,
                 const Rcpp::IntegerVector& re_group, double prior_beta_sd,
                 double prior_sigma_re_scale) {
    // Every per-observation region below goes through tulpa_parallel_for: at a
    // team of one it runs a plain loop rather than entering libgomp, and these
    // sit inside the Gibbs sweep, so the entry would be paid five times per
    // iteration. Each row writes its own slots, so the routes are bit-identical.
    const int team = n_threads_team;
    auto update_fixed_predictor = [&](int i) {
        double value = 0.0;
        for (int j = 0; j < p; j++) value += X(i, j) * beta[j];
        X_beta[i] = value;
    };
    // 1. Compute linear predictor
    tulpa_parallel_for(team, N, [&](int i) {
        update_fixed_predictor(i);
        re_contrib[i] = (n_re_groups > 0) ? re[re_group[i] - 1] : 0.0;
        eta[i] = X_beta[i] + re_contrib[i] + spatial_contrib[i];
    });

    // 2. Sample omega ~ PG(n, eta) — NOT parallelized (R's RNG not thread-safe)
    for (int i = 0; i < N; i++) {
        omega[i] = rpg_int(n_trials[i], eta[i]);
    }

    // 3. Update beta
    tulpa_parallel_for(team, N, [&](int i) {
        offset[i] = re_contrib[i] + spatial_contrib[i];
    });
    beta = update_beta(kappa, omega, X, offset, prior_beta_sd);

    // 4. Recompute X_beta
    tulpa_parallel_for(team, N, [&](int i) {
        update_fixed_predictor(i);
    });

    // 5. Update random effects
    if (n_re_groups > 0) {
        tulpa_parallel_for(team, N, [&](int i) {
            offset[i] = X_beta[i] + spatial_contrib[i];
        });
        re = update_re(kappa, omega, offset, re_group, n_re_groups, sigma_re.sigma);
        pg_update_scale_halfcauchy(re, prior_sigma_re_scale, sigma_re);

        tulpa_parallel_for(team, N, [&](int i) {
            re_contrib[i] = re[re_group[i] - 1];
        });
    }
  }

  void require_intercept(const char* what) const {
    pg_require_intercept(has_intercept, what);
  }

  // Absorb a level removed from a latent field into the intercept, keeping eta
  // unchanged, and refresh the cached X*beta the rest of the sweep reads.
  void absorb_level(double level) {
    if (level == 0.0) return;
    beta[0] += level;
    for (int i = 0; i < N; i++) X_beta[i] += level;
  }

  // The terms every binomial Polya-Gamma target shares, at the current state:
  // the binomial log-likelihood at eta = X beta + re + field_contrib, the
  // Gaussian fixed-effect prior, and -- when the kernel carries an iid block --
  // its Gaussian density and the half-Cauchy on its SD. `field_contrib` is the
  // per-observation structured contribution (nullptr: none).
  double log_joint_common(const Rcpp::IntegerVector& y,
                          const Rcpp::IntegerVector& n_trials,
                          const double* field_contrib,
                          double prior_beta_sd,
                          double prior_sigma_re_scale) const {
    double lp = 0.0;
    for (int i = 0; i < N; i++) {
      const double e = X_beta[i] + re_contrib[i] +
                       (field_contrib ? field_contrib[i] : 0.0);
      lp += glmm_elt(GLMMFamily::Binomial, e, y[i], n_trials[i], 0.0).l;
    }
    lp += pg_log_normal_iid(beta.begin(), p, prior_beta_sd);
    if (n_re_groups > 0) {
      lp += pg_log_normal_iid(re.begin(), n_re_groups, sigma_re.sigma) +
            pg_log_halfcauchy(sigma_re.sigma, prior_sigma_re_scale);
    }
    return lp;
  }

  // Store the common draws at a retained iteration.
  // `field_contrib` is the per-observation structured contribution at the
  // state being saved (nullptr: none), the same one log_joint_common() reads.
  // The stored eta is rebuilt from it: the working `eta` is filled at the top
  // of core_step(), before beta, the random effects and the field
  // move, so it belongs to the previous draw.
  void save(int save_idx, const double* field_contrib) {
    if (save_idx < 0 || save_idx >= n_save) {
      tulpa::stop("Draw index %d is outside the %d allocated row(s).",
                 {save_idx, n_save});
    }
    for (int j = 0; j < p; j++) beta_draws(save_idx, j) = beta[j];
    for (int g = 0; g < n_re_groups; g++) re_draws(save_idx, g) = re[g];
    sigma_re_draws[save_idx] = sigma_re.sigma;
    if (store_eta) {
      for (int i = 0; i < N; i++) {
        eta_draws(save_idx, i) = X_beta[i] + re_contrib[i] +
                                 (field_contrib ? field_contrib[i] : 0.0);
      }
    }
  }
};

// ============================================================================
// NNGP scale update: the field by its full conditional under the NNGP joint
// density, then (sigma2, phi).
//
// The NNGP density factorizes over the ordering as
//   p(w) = prod_i N(w_i | B_i' w_{N(i)}, F_i),
// so the full conditional of w_i carries its own factor AND every factor j for
// which i is a parent: each contributes B_j[t]^2 / F_j to the precision and
// B_j[t] (w_j - sum_{t' != t} B_j[t'] w_{N(j), t'}) / F_j to the
// precision-weighted mean. `sum_omega` / `sum_resid` are the Polya-Gamma
// likelihood aggregates for this scale.
//
// sigma2 carries a PC prior (P(sigma > U) = alpha) and is drawn by a
// random-walk Metropolis step on log sigma2; phi carries the PC range prior
// (PgRangePrior) and a log-random-walk Metropolis step on the NNGP density.
// Both read the same factor pass, since B is scale-free and F scales linearly.
// ============================================================================
// One single-site Gibbs sweep over the field, at the current factors: each
// location from its own full conditional under the NNGP prior plus the
// Polya-Gamma data term. Valid because the prior precision is SPARSE, so a
// location's conditional reads only its parents and children.
//
// A field whose contribution to eta is projected (restricted spatial
// regression) has no such conditional -- the projector couples every pair --
// and takes the dense draw `pg_nngp_precision_dense()` builds the precision
// for instead.
inline void pg_nngp_field_sweep(PgNngpScale& sc,
                                const std::vector<double>& sum_omega,
                                const std::vector<double>& sum_resid) {
  const PgNngpTopology& top = sc.top;
  for (int i = 0; i < top.n; i++) {
    const int obs_i = top.orig[i];

    const PgNngpCond pr =
        pg_nngp_field_conditional(top, sc.fac, sc.w, sc.sigma2, i);

    // Polya-Gamma data term.
    const double tau_post = pr.prec + sum_omega[obs_i];
    const double mean_num = pr.mean_num + sum_resid[obs_i];

    sc.w[obs_i] = R::rnorm(mean_num / tau_post, 1.0 / std::sqrt(tau_post));
  }
}

// The NNGP prior precision as a dense n x n matrix, row-major and indexed by
// ORIGINAL location id (the indexing `sc.w` and every per-location statistic
// use).
//
// Lambda = (I - A)' D^-1 (I - A) / sigma2, the same matrix
// `pg_nngp_field_conditional()` reads one row of: row j of (I - A) carries 1 at
// location `orig[j]` and -B[j][t] at each parent, and D_jj = sigma2 F_j. Built
// by accumulating each factor's rank-one outer product, so the assembled matrix
// and the sweep's conditionals cannot disagree about what the prior is.
//
// Only a caller that needs the JOINT precision assembles this -- a projected
// field, whose full conditional is dense -- so the sparse sweep pays nothing.
inline void pg_nngp_precision_dense(const PgNngpTopology& top,
                                    const PgNngpFactors& fac, double sigma2,
                                    std::vector<double>& Lambda) {
  const int n = top.n;
  Lambda.assign(static_cast<size_t>(n) * n, 0.0);
  std::vector<int> idx;
  std::vector<double> val;
  idx.reserve(top.nn + 1);
  val.reserve(top.nn + 1);
  for (int j = 0; j < n; j++) {
    const size_t jb = static_cast<size_t>(j) * top.nn;
    idx.clear();
    val.clear();
    idx.push_back(top.orig[j]);
    val.push_back(1.0);
    for (int t = 0; t < top.cnt[j]; t++) {
      idx.push_back(top.parent_orig[jb + t]);
      val.push_back(-fac.B[jb + t]);
    }
    const double d = 1.0 / (sigma2 * fac.F[j]);
    for (size_t a = 0; a < idx.size(); a++) {
      const size_t ra = static_cast<size_t>(idx[a]) * n;
      for (size_t b = 0; b < idx.size(); b++) {
        Lambda[ra + idx[b]] += d * val[a] * val[b];
      }
    }
  }
}

// The marginal variance and the range, given the field. Metropolis on both, on
// the log scale; reads `sc.w` and `sc.fac` and leaves `sc.fac` at the accepted
// phi. Shared by the sparse-sweep kernels and the projected one, which differ
// only in how the field itself was drawn.
inline void pg_nngp_hyper_update(
    PgNngpScale& sc, int cov_type,
    const Rcpp::NumericMatrix& coords, const Rcpp::NumericMatrix& nn_dist,
    double prior_sigma_U, double prior_sigma_alpha,
    const PgRangePrior& range_prior
) {
  const PgNngpTopology& top = sc.top;
  const int n = top.n;

  // sigma2 | w, phi: the NNGP density contributes
  // -0.5 n log sigma2 - 0.5 Q0 / sigma2, the PC prior -lambda sqrt(sigma2),
  // and the log-scale proposal its Jacobian.
  const double Q0 = pg_nngp_quadform(top, sc.fac, sc.w);
  {
    const double u_curr = std::log(sc.sigma2);
    const double u_prop = R::rnorm(u_curr, 0.15);
    const double s2_prop = tulpa_linalg::safe_exp(u_prop);
    if (std::isfinite(s2_prop) && s2_prop > 0.0) {
      auto log_target = [&](double u, double s2) {
        return -0.5 * n * u - 0.5 * Q0 / s2
             + pg_log_prior_sigma2_pc(s2, prior_sigma_U, prior_sigma_alpha) + u;
      };
      const double lr = log_target(u_prop, s2_prop) - log_target(u_curr, sc.sigma2);
      if (std::isfinite(lr) && std::log(R::runif(0, 1)) < lr) sc.sigma2 = s2_prop;
    }
  }

  // phi | w, sigma2: random-walk Metropolis on u = log phi. The target in u is
  // the NNGP density times the PC prior on phi times the Jacobian
  // |d phi / d u| = phi; the proposal is symmetric in u.
  const double phi_prop = sc.phi * tulpa_linalg::safe_exp(R::rnorm(0, 0.1));
  const double lp_prop = range_prior.log_density(phi_prop);
  if (std::isfinite(lp_prop)) {
    pg_nngp_factors(phi_prop, cov_type, coords, nn_dist, top, sc.fac_prop);
    double ll_curr = 0.0, ll_prop = 0.0;
    for (int i = 0; i < n; i++) {
      const double rc = sc.w[top.orig[i]] - pg_nngp_parent_mean(top, sc.fac, sc.w, i);
      const double rp = sc.w[top.orig[i]] - pg_nngp_parent_mean(top, sc.fac_prop, sc.w, i);
      const double vc = sc.sigma2 * sc.fac.F[i];
      const double vp = sc.sigma2 * sc.fac_prop.F[i];
      ll_curr += -0.5 * std::log(vc) - 0.5 * rc * rc / vc;
      ll_prop += -0.5 * std::log(vp) - 0.5 * rp * rp / vp;
    }
    const double log_ratio = ll_prop - ll_curr +
                             lp_prop - range_prior.log_density(sc.phi) +
                             std::log(phi_prop / sc.phi);
    if (std::isfinite(log_ratio) && std::log(R::runif(0, 1)) < log_ratio) {
      sc.phi = phi_prop;
      // The factors of the accepted phi, so `sc.fac` is always the current one.
      std::swap(sc.fac, sc.fac_prop);
    }
  }
}

// The whole scale update for a field whose conditional is sparse: refresh the
// factors at the current range, sweep the field, then move the hyperparameters.
inline void pg_nngp_scale_update(
    PgNngpScale& sc, int cov_type,
    const Rcpp::NumericMatrix& coords, const Rcpp::NumericMatrix& nn_dist,
    const std::vector<double>& sum_omega, const std::vector<double>& sum_resid,
    double prior_sigma_U, double prior_sigma_alpha,
    const PgRangePrior& range_prior
) {
  pg_nngp_factors(sc.phi, cov_type, coords, nn_dist, sc.top, sc.fac);
  pg_nngp_field_sweep(sc, sum_omega, sum_resid);
  pg_nngp_hyper_update(sc, cov_type, coords, nn_dist,
                       prior_sigma_U, prior_sigma_alpha, range_prior);
}

// A scale at its starting (sigma2, phi), its field at zero.
inline PgNngpScale pg_nngp_scale_init(int n_spatial, double sigma2, double phi,
                                      const Rcpp::IntegerMatrix& nn_idx,
                                      const Rcpp::NumericMatrix& nn_dist,
                                      const Rcpp::IntegerVector& nn_order,
                                      int nn) {
  PgNngpScale sc;
  if (!std::isfinite(sigma2) || sigma2 <= 0 || !std::isfinite(phi) || phi <= 0) {
    tulpa::stop("NNGP initial variance and range must be positive and finite.");
  }
  sc.sigma2 = sigma2;
  sc.phi = phi;
  sc.top = pg_nngp_topology(nn_idx, nn_dist, nn_order, n_spatial, nn);
  sc.w.assign(n_spatial, 0.0);
  return sc;
}

inline void pg_check_nngp_locations(int N, int n_spatial, const Rcpp::NumericMatrix& coords) {
  if (N != n_spatial) {
    tulpa::stop("The NNGP Gibbs kernel maps observation i to location i, so it "
               "needs one observation per location: got %d observation(s) for "
               "%d location(s).", {N, n_spatial});
  }
  if (coords.nrow() != n_spatial) {
    tulpa::stop("`coords` has %d row(s) but `n_spatial` is %d.",
               {static_cast<int>(coords.nrow()), n_spatial});
  }
}

// One NNGP scale's step inside a Polya-Gamma sweep with one observation per
// location: the data aggregates at offset X beta + re (+ `other`, the
// per-observation contribution of any further field the scale is conditioned
// on; nullptr: none), the field and its hyperparameters, then the level the
// scale shares with the intercept, drawn from its conditional and absorbed
// into the intercept. Writes the scale's field into `contrib`.
inline void pg_nngp_scale_step(
    PgGibbsCommon& C, PgNngpScale& sc, const double* other, int cov_type,
    const Rcpp::NumericMatrix& coords, const Rcpp::NumericMatrix& nn_dist,
    std::vector<double>& sum_omega, std::vector<double>& sum_resid,
    double prior_sigma_U, double prior_sigma_alpha,
    const PgRangePrior& range_prior,
    double prior_beta_sd, double* contrib
) {
  const int n_spatial = static_cast<int>(sc.w.size());
  if (other) {
    for (int i = 0; i < C.N; i++) {
      C.offset[i] = C.X_beta[i] + C.re_contrib[i] + other[i];
    }
  } else {
    for (int i = 0; i < C.N; i++) {
      C.offset[i] = C.X_beta[i] + C.re_contrib[i];
    }
  }
  pg_accumulate_stats(C.N, nullptr, n_spatial, C.omega.begin(),
                      C.kappa.begin(), C.offset.begin(),
                      sum_omega.data(), sum_resid.data());
  pg_nngp_scale_update(sc, cov_type, coords, nn_dist, sum_omega, sum_resid,
                       prior_sigma_U, prior_sigma_alpha, range_prior);
  double prec_field = 0.0, lin_field = 0.0;
  pg_nngp_level_terms(sc, prec_field, lin_field);
  const double c = pg_draw_intercept_level(C.beta[0], prior_beta_sd,
                                           prec_field, lin_field);
  for (int s = 0; s < n_spatial; s++) sc.w[s] -= c;
  C.absorb_level(c);
  for (int s = 0; s < n_spatial; s++) contrib[s] = sc.w[s];
}

} // namespace tulpa

#endif // TULPA_PG_SHARED_H
