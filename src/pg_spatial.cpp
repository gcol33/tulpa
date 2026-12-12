// pg_spatial.cpp
// Spatial random effects for PG Gibbs sampler
// Implements ICAR (Intrinsic CAR) prior for areal data

#include "bym2_mixing.h"
#include "pg_spatial.h"
#include "pg_shared.h"
#include "sparse_hessian.h"   // SparseHessianBuilder, SparseCholeskySolver
#include "small_dense_sym.h"  // SmallChol
#include <Rcpp.h>
#include <cmath>
#include <vector>

using namespace Rcpp;

namespace tulpa {

// ---------------------------------------------------------------------
// ICAR (Intrinsic Conditional Autoregressive) prior
// ---------------------------------------------------------------------

void update_spatial_icar(
    const NumericVector& kappa,
    const NumericVector& omega,
    const NumericVector& offset,
    const IntegerVector& group,
    const PgIcarPrior& prior,
    double tau,
    double beta0,
    double prior_beta_sd,
    NumericVector& phi,
    double& removed_mean
) {
  const PgAdjacency& adj = prior.adj;
  const int N = kappa.size();
  const int J = adj.n;

  std::vector<double> sum_omega(J, 0.0), sum_resid(J, 0.0);
  pg_accumulate_stats(N, group.begin(), J, omega.begin(), kappa.begin(),
                      offset.begin(), sum_omega.data(), sum_resid.data());
  PgInterceptLevel level(beta0, 0.0, prior_beta_sd, 1.0, phi.begin(), J);
  PgIcarSweep sweep(prior, phi.begin());

  // Single-site sweep. Each neighbour sum reads the current phi, so a
  // neighbour the sweep has already reached contributes its new value and one
  // it has not contributes the previous sweep's.
  for (int j = 0; j < J; j++) {
    double neighbor_sum = 0.0;
    for (int e = adj.row_ptr[j]; e < adj.row_ptr[j + 1]; e++) {
      neighbor_sum += phi[adj.col_idx[e]];
    }

    double prior_prec = 0.0, prior_num = 0.0;
    sweep.site(j, phi[j], neighbor_sum, tau, prior_prec, prior_num);
    double prec = prior_prec + sum_omega[j];
    double mean_num = prior_num + sum_resid[j];
    level.add(phi[j], prec, mean_num);

    const double x_new = R::rnorm(mean_num / prec, std::sqrt(1.0 / prec));
    level.moved(phi[j], x_new);
    sweep.moved(j, phi[j], x_new);
    phi[j] = x_new;
  }

  // Component-level block update: delta_c shifts every unit of component c.
  // Q is invariant to it, so the conditional is the likelihood's,
  // N((B_c - C_c)/A_c, 1/A_c) with A_c = sum_omega, B_c = sum_resid and
  // C_c = sum_omega * phi over the component, times the augmentation's factor:
  // under sum_c n_c delta_c = 0 the weighted total does not move, and
  // (S_c + n_c delta_c)^2 / n_c adds precision tau n_c and -tau S_c to the
  // precision-weighted mean. The constraint holds the overall field level
  // fixed -- that direction is confounded with the intercept and is handled by
  // the centring below. Without this the k - 1 component contrasts move only
  // through the single-site sweep and mix at the rate of a random walk across
  // the components.
  const int k = adj.n_components;
  if (k > 1) {
    std::vector<double> A(k, 0.0), Bnum(k, 0.0), S(k, 0.0), d(k, 0.0);
    const std::vector<int>& n_c = prior.comp_size;
    for (int j = 0; j < J; j++) {
      const int c = adj.component[j];
      A[c] += sum_omega[j];
      Bnum[c] += sum_resid[j] - sum_omega[j] * phi[j];
      S[c] += phi[j];
    }
    for (int c = 0; c < k; c++) {
      A[c] += tau * n_c[c];
      Bnum[c] -= tau * S[c];
      d[c] = R::rnorm(Bnum[c] / A[c], std::sqrt(1.0 / A[c]));
    }
    // Condition on sum_c n_c delta_c = 0 (kriging correction against the
    // independent N(m_c, 1/A_c) draws).
    double aSa = 0.0, ad = 0.0;
    for (int c = 0; c < k; c++) {
      aSa += static_cast<double>(n_c[c]) * n_c[c] / A[c];
      ad += n_c[c] * d[c];
    }
    for (int c = 0; c < k; c++) d[c] -= (n_c[c] / A[c]) * ad / aSa;
    for (int j = 0; j < J; j++) phi[j] += d[adj.component[j]];
  }

  // Centre the spatial effects (sum-to-zero) and report the removed mean so the
  // caller can absorb it into the intercept -- eta is then unchanged and the
  // move is posterior-invariant. Discarding the mean instead lags the intercept
  // behind the field each sweep and drives tau.
  double mean_phi = 0.0;
  for (int j = 0; j < J; j++) mean_phi += phi[j];
  mean_phi /= J;

  for (int j = 0; j < J; j++) phi[j] -= mean_phi;
  removed_mean = mean_phi;
}

double update_tau_icar(
    const NumericVector& phi,
    const PgIcarPrior& prior,
    double tau,
    double prior_sigma_U,
    double prior_sigma_alpha
) {
  const double quad_form = prior.quad(phi.begin());

  double sigma = 1.0 / std::sqrt(tau);
  pg_update_scale_pc(quad_form, prior.rank(), prior_sigma_U,
                     prior_sigma_alpha, sigma);
  return 1.0 / (sigma * sigma);
}

// ---------------------------------------------------------------------
// BYM2 (scaled version of BYM)
// ---------------------------------------------------------------------

// BYM2 decomposes spatial effect as:
// u = sigma * (sqrt(rho) * phi_scaled * scale_factor + sqrt(1-rho) * theta)
// where:
//   phi_scaled is scaled ICAR (sum to zero, variance ~1)
//   theta is iid N(0,1)
//   sigma is total SD
//   rho is proportion of variance from structured component
//   scale_factor is computed from eigenvalues of Q

struct PgBym2Field::Impl {
  const PgIcarPrior& prior;
  int J = 0, K = 0;
  std::vector<int> local;       // unit -> index in the joint block, -1: swept
  std::vector<int> block;       // joint-block index -> unit
  std::vector<int> swept;       // units of components no observation reaches
  std::vector<char> comp_data;  // per component: reached by an observation
  std::vector<int> comp_block;  // component -> column of V, -1: swept
  int K_block = 0;
  SparseHessianBuilder S;
  std::vector<int> diag_slot;
  std::vector<int> edge_slot;   // per adjacency entry (row-major CSR), -1: upper
  SparseCholeskySolver solver;

  Impl(const PgIcarPrior& p, const IntegerVector& group,
       const IntegerVector& n_trials) : prior(p) {
    const PgAdjacency& adj = prior.adj;
    J = adj.n;
    K = adj.n_components;
    comp_data.assign(K, 0);
    for (R_xlen_t i = 0; i < group.size(); ++i) {
      if (n_trials[i] > 0) comp_data[adj.component[group[i] - 1]] = 1;
    }
    comp_block.assign(K, -1);
    for (int c = 0; c < K; ++c) if (comp_data[c]) comp_block[c] = K_block++;
    local.assign(J, -1);
    for (int j = 0; j < J; ++j) {
      if (comp_data[adj.component[j]]) {
        local[j] = static_cast<int>(block.size());
        block.push_back(j);
      } else {
        swept.push_back(j);
      }
    }
    const int n1 = static_cast<int>(block.size());
    std::vector<std::pair<int, int>> pattern;
    for (int k = 0; k < n1; ++k) pattern.push_back({k, k});
    for (int k = 0; k < n1; ++k) {
      const int j = block[k];
      for (int e = adj.row_ptr[j]; e < adj.row_ptr[j + 1]; ++e) {
        const int l = local[adj.col_idx[e]];
        if (l < k) pattern.push_back({k, l});
      }
    }
    S.init(n1, pattern);
    diag_slot.resize(n1);
    for (int k = 0; k < n1; ++k) diag_slot[k] = S.lookup(k, k);
    edge_slot.assign(adj.col_idx.size(), -1);
    for (int k = 0; k < n1; ++k) {
      const int j = block[k];
      for (int e = adj.row_ptr[j]; e < adj.row_ptr[j + 1]; ++e) {
        const int l = local[adj.col_idx[e]];
        if (l < k) edge_slot[e] = S.lookup(k, l);
      }
    }
  }

  // G with R = U G U', U = [1_c]: the augmentation diag(w_c / J_c) - w w' / W
  // of a disconnected map and kappa 1 1', the intercept factor along the
  // field's sum. Row-major K x K.
  std::vector<double> low_rank(double kappa) const {
    std::vector<double> G(static_cast<size_t>(K) * K, kappa);
    if (prior.augmented) {
      std::vector<double> wc(K, 1.0);
      for (int j = 0; j < J; ++j) wc[prior.adj.component[j]] = prior.weight(j);
      for (int c = 0; c < K; ++c) {
        G[static_cast<size_t>(c) * K + c] += wc[c] / prior.comp_size[c];
        for (int d = 0; d < K; ++d) {
          G[static_cast<size_t>(c) * K + d] -= wc[c] * wc[d] / prior.W;
        }
      }
    }
    return G;
  }
};

PgBym2Field::PgBym2Field(const PgIcarPrior& prior, const IntegerVector& group,
                         const IntegerVector& n_trials)
    : impl_(new Impl(prior, group, n_trials)) {}

PgBym2Field::~PgBym2Field() { delete impl_; }

void PgBym2Field::update(
    const NumericVector& kappa,
    const NumericVector& omega,
    const NumericVector& offset,
    const IntegerVector& group,
    NumericVector& phi_scaled,
    NumericVector& theta,
    double sigma_spatial,
    double rho,
    double scale_factor,
    double beta0,
    double prior_beta_sd,
    NumericVector& u,
    double& removed_mean
) {
  Impl& m = *impl_;
  const PgIcarPrior& prior = m.prior;
  const PgAdjacency& adj = prior.adj;
  const int N = kappa.size();
  const int J = m.J, K = m.K;

  // a: the structured component's load, c: the unstructured one's.
  const double a = sigma_spatial * bym2_sd_structured(rho) * scale_factor;
  const double c = sigma_spatial * bym2_sd_unstructured(rho);
  const double inv_sd2 = 1.0 / (prior_beta_sd * prior_beta_sd);
  const double g = a / J;  // the intercept factor reads b + g 1' phi

  // Per-unit Polya-Gamma aggregates against the non-field offset.
  std::vector<double> W(J, 0.0), R(J, 0.0);
  pg_accumulate_stats(N, group.begin(), J, omega.begin(), kappa.begin(),
                      offset.begin(), W.data(), R.data());

  // Units of components no observation reaches: the single-site sweep, theta
  // carries no data there so the conditional is the prior's and the level's.
  if (!m.swept.empty()) {
    PgInterceptLevel level(beta0, 0.0, prior_beta_sd, a, phi_scaled.begin(), J);
    PgIcarSweep sweep(prior, phi_scaled.begin());
    for (int j : m.swept) {
      double nb = 0.0;
      for (int e = adj.row_ptr[j]; e < adj.row_ptr[j + 1]; e++) {
        nb += phi_scaled[adj.col_idx[e]];
      }
      double prec = 0.0, num = 0.0;
      sweep.site(j, phi_scaled[j], nb, 1.0, prec, num);
      level.add(phi_scaled[j], prec, num);
      const double x_new = R::rnorm(num / prec, std::sqrt(1.0 / prec));
      level.moved(phi_scaled[j], x_new);
      sweep.moved(j, phi_scaled[j], x_new);
      phi_scaled[j] = x_new;
    }
  }

  // The joint block, given the swept units.
  const int n1 = static_cast<int>(m.block.size());
  if (n1 > 0) {
    const std::vector<double> G = m.low_rank(g * g * inv_sd2);
    std::vector<double> comp_sum(K, 0.0);
    for (int j : m.swept) comp_sum[adj.component[j]] += phi_scaled[j];

    // theta integrated out of unit j's factor exp(-W (a x + c t)^2 / 2 +
    // R (a x + c t) - t^2 / 2): precision W a^2 / (1 + W c^2) and linear term
    // R a / (1 + W c^2) on x.
    m.S.zero();
    std::vector<double> h(n1);
    for (int k = 0; k < n1; ++k) {
      const int j = m.block[k];
      const double shrink = 1.0 / (1.0 + W[j] * c * c);
      m.S.values[m.diag_slot[k]] +=
          prior.weight(j) * adj.degree(j) + W[j] * a * a * shrink;
      for (int e = adj.row_ptr[j]; e < adj.row_ptr[j + 1]; e++) {
        if (m.edge_slot[e] >= 0) m.S.values[m.edge_slot[e]] -= prior.weight(j);
      }
      // The intercept factor's linear term and the low-rank coupling to the
      // swept components' sums.
      const int cj = adj.component[j];
      double cross = 0.0;
      for (int f = 0; f < K; ++f) {
        if (!m.comp_data[f]) cross += G[static_cast<size_t>(cj) * K + f] * comp_sum[f];
      }
      h[k] = R[j] * a * shrink - g * beta0 * inv_sd2 - cross;
    }
    cholmod_sparse A = m.S.as_cholmod(nullptr);
    m.solver.ensure_analyzed(&A, m.S.pattern_generation);
    if (!m.solver.factorize(&A)) {
      tulpa::stop("The BYM2 structured component's joint conditional precision "
                  "is not positive definite.");
    }

    // V = U_block F with G_block = F F' (G restricted to the components the
    // block holds is positive definite: kappa > 0 covers the constant
    // direction the augmentation leaves free).
    const int Kb = m.K_block;
    std::vector<double> Gb(static_cast<size_t>(Kb) * Kb);
    std::vector<int> comps;
    for (int cc = 0; cc < K; ++cc) if (m.comp_data[cc]) comps.push_back(cc);
    for (int r1 = 0; r1 < Kb; ++r1)
      for (int r2 = 0; r2 < Kb; ++r2)
        Gb[static_cast<size_t>(r1) * Kb + r2] =
            G[static_cast<size_t>(comps[r1]) * K + comps[r2]];
    SmallChol F;
    F.factor(Gb, Kb);
    if (!F.ok) {
      tulpa::stop("The BYM2 field's low-rank prior term is not positive definite.");
    }
    std::vector<double> V(static_cast<size_t>(n1) * Kb, 0.0);  // column-major
    for (int k = 0; k < n1; ++k) {
      const int col = m.comp_block[adj.component[m.block[k]]];
      for (int q = 0; q <= col; ++q) {
        V[static_cast<size_t>(q) * n1 + k] = F.L[static_cast<size_t>(col) * Kb + q];
      }
    }

    // xS ~ N(S^-1 h, S^-1); the Woodbury step below turns it into a draw from
    // N(P^-1 h, P^-1), P = S + V V':
    //   y = xS - S^-1 V M^-1 (V' xS + z),  M = I + V' S^-1 V,  z ~ N(0, I).
    std::vector<double> mean(n1), eps(n1), xs(n1), SV(static_cast<size_t>(n1) * Kb);
    for (int k = 0; k < n1; ++k) eps[k] = R::rnorm(0.0, 1.0);
    if (!m.solver.solve(h.data(), mean.data(), n1) ||
        !m.solver.apply_inv_chol_factor(eps.data(), xs.data(), n1, 1) ||
        !m.solver.solve(V.data(), SV.data(), n1, Kb)) {
      tulpa::stop("The BYM2 structured component's joint draw solve failed.");
    }
    for (int k = 0; k < n1; ++k) xs[k] += mean[k];
    std::vector<double> M(static_cast<size_t>(Kb) * Kb, 0.0), rhs(Kb), t(Kb);
    for (int q1 = 0; q1 < Kb; ++q1) {
      double vx = 0.0;
      for (int k = 0; k < n1; ++k) vx += V[static_cast<size_t>(q1) * n1 + k] * xs[k];
      rhs[q1] = vx + R::rnorm(0.0, 1.0);
      for (int q2 = 0; q2 < Kb; ++q2) {
        double s = 0.0;
        for (int k = 0; k < n1; ++k) {
          s += V[static_cast<size_t>(q1) * n1 + k] * SV[static_cast<size_t>(q2) * n1 + k];
        }
        M[static_cast<size_t>(q1) * Kb + q2] = s + (q1 == q2 ? 1.0 : 0.0);
      }
    }
    SmallChol Mf;
    Mf.factor(M, Kb);
    if (!Mf.ok) tulpa::stop("The BYM2 joint draw's capacitance is not positive definite.");
    Mf.solve(rhs.data(), t.data());
    for (int k = 0; k < n1; ++k) {
      double corr = 0.0;
      for (int q = 0; q < Kb; ++q) corr += SV[static_cast<size_t>(q) * n1 + k] * t[q];
      const double x = xs[k] - corr;
      if (!std::isfinite(x)) {
        tulpa::stop("The BYM2 structured component's joint draw is not finite.");
      }
      phi_scaled[m.block[k]] = x;
    }
  }

  // theta | phi, unit by unit: precision 1 + W c^2, linear term c (R - W a x).
  for (int j = 0; j < J; j++) {
    const double prec = 1.0 + W[j] * c * c;
    const double num = c * (R[j] - W[j] * a * phi_scaled[j]);
    theta[j] = R::rnorm(num / prec, std::sqrt(1.0 / prec));
  }

  // Centre phi_scaled (sum-to-zero on the structured component) and report the
  // field level removed from u, so the caller can absorb it into the intercept
  // -- eta is then unchanged (PgInterceptLevel: a map onto a representative).
  double mean_phi = 0.0;
  for (int j = 0; j < J; j++) mean_phi += phi_scaled[j];
  mean_phi /= J;
  for (int j = 0; j < J; j++) phi_scaled[j] -= mean_phi;
  removed_mean = a * mean_phi;

  for (int j = 0; j < J; j++) u[j] = a * phi_scaled[j] + c * theta[j];
}

// Continuous Beta-prior mixing-weight conditional, sampled on logit(rho).
double update_rho_bym2(
    const NumericVector& phi_scaled,
    const NumericVector& theta,
    double sigma_spatial,
    double scale_factor,
    const NumericVector& sum_omega,
    const NumericVector& sum_resid,
    double rho,
    double alpha,
    double beta
) {
  auto log_density = [&](double x) {
    const double r = x >= 0.0 ? 1.0 / (1.0 + std::exp(-x))
                              : std::exp(x) / (1.0 + std::exp(x));
    if (!(r > 0.0 && r < 1.0)) return R_NegInf;
    double lp = pg_bym2_rho_log_prior(r, alpha, beta) + std::log(r) + std::log1p(-r);
    const double sr = bym2_sd_structured(r);
    const double si = bym2_sd_unstructured(r);
    for (int j = 0; j < phi_scaled.size(); ++j) {
      const double u = sigma_spatial * (sr * phi_scaled[j] * scale_factor + si * theta[j]);
      lp += sum_resid[j] * u - 0.5 * sum_omega[j] * u * u;
    }
    return lp;
  };
  auto uniform = []() { return R::runif(0.0, 1.0); };
  const double x = slice_univariate(std::log(rho) - std::log1p(-rho), log_density, uniform);
  return x >= 0.0 ? 1.0 / (1.0 + std::exp(-x)) : std::exp(x) / (1.0 + std::exp(x));
}

double pg_bym2_rho_log_prior(double rho, double alpha, double beta) {
  return R::dbeta(rho, alpha, beta, 1);
}
// Update sigma_spatial from its Polya-Gamma full conditional given the
// standardized BYM2 field v_j = sqrt(rho)*phi_scaled_j*scale_factor +
// sqrt(1-rho)*theta_j, where u_j = sigma * v_j. The standardized field is
// fixed in this conditional. The PG likelihood is Gaussian in sigma:
//   exp(sigma * A - 0.5 * sigma^2 * B),  A = sum_j sum_resid_j v_j,
//                                        B = sum_j sum_omega_j v_j^2.
// The PC prior contributes -lambda sigma, giving a positive-truncated
// N((A-lambda)/B, 1/B) conditional.
double update_sigma_spatial_bym2(
    const NumericVector& phi_scaled,
    const NumericVector& theta,
    double rho,
    double scale_factor,
    const NumericVector& sum_omega,
    const NumericVector& sum_resid,
    double prior_sigma_U,
    double prior_sigma_alpha
) {
  int J = phi_scaled.size();
  double sqrt_rho = bym2_sd_structured(rho);
  double sqrt_1_rho = bym2_sd_unstructured(rho);

  double A = 0.0, B = 0.0;
  for (int j = 0; j < J; j++) {
    double v_j = sqrt_rho * phi_scaled[j] * scale_factor + sqrt_1_rho * theta[j];
    A += sum_resid[j] * v_j;
    B += sum_omega[j] * v_j * v_j;
  }

  const double lambda = pc_rate(prior_sigma_U, prior_sigma_alpha);
  if (B == 0.0) return R::rexp(1.0 / lambda);
  return rtruncnorm_pos(A - lambda, B);
}

} // namespace tulpa
