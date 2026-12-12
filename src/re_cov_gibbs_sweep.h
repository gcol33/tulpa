// re_cov_gibbs_sweep.h
// Cohesive C++ Metropolis-within-Gibbs sweep for random-effect covariances Sigma
// (the engine behind tulpa_re_cov_gibbs). It samples the exact joint posterior
// p(beta, {b_m}, {Sigma_m} | y) with one likelihood source -- the native
// SingleArmGLMMOracle (glmm_oracle.h) -- replacing the duplicated R per-row
// density. The estimator is unchanged from the R sampler:
//
//   * beta | b, Sigma      -- random-walk Metropolis. The total data log-lik is
//                             evaluated over ONE block's group partition (every
//                             grouping factor partitions all observations), with
//                             the other blocks' RE contributions carried in that
//                             block's per-observation offset; plus a Gaussian
//                             beta prior. Proposal shape = supplied L_beta.
//                             Then a Newton-step Metropolis move on the same
//                             conditional (Gamerman 1997): the proposal is the
//                             Laplace approximation at the current point,
//                             N(beta + P^-1 g, P^-1), g and P the gradient and
//                             negative Hessian of log p(beta | b, Sigma, y),
//                             accepted against the reverse proposal. On a
//                             near-Gaussian conditional it is close to an
//                             independent draw, which a random walk is not.
//   * b_{m,g} | beta, Sigma -- per-(block, group) random-walk Metropolis. eta =
//                             X beta + (other blocks' RE) + Z_m b; the MH ratio
//                             is the group log-lik + the Gaussian RE log-prior
//                             -0.5 b' Q_m b. Proposal shape = supplied per-group
//                             Cholesky L_g (the pilot Laplace posterior block).
//   * Sigma_m | b_m         -- exact conjugate inverse-Wishart per block (full =>
//                             matrix IW; diagonal => per-coordinate scalar IW).
//   * (beta_A, b_{m,A})     -- exact Gaussian draw along the translation that
//                             leaves eta unchanged, wherever a block's design
//                             column repeats a fixed-effect column
//                             (translate_aliased_block).
//
// The shared linear predictor xb + sum_m re_contrib_m is maintained incrementally
// so each block update sees the others held fixed (the cross-block eta coupling
// the R sampler did via `base = xb + (re_total - re_contrib_m)`). The starting
// scales, target acceptance rates, Robbins-Monro burn-in adaptation and accept
// test are the shared primitives in rwmh.h, so this sweep and the subspace
// debias (subspace_debias.h) run the same random walk rather than two copies of
// it. All randomness goes through R's RNG (R::rnorm / R::rchisq / R::unif_rand),
// so set.seed in R reproduces a run.

#ifndef TULPA_RE_COV_GIBBS_SWEEP_H
#define TULPA_RE_COV_GIBBS_SWEEP_H

#include "glmm_oracle.h"
#include "rwmh.h"
#include <RcppEigen.h>
#include <Rcpp.h>          // R::rnorm, R::rchisq, R::unif_rand, R::dnorm
#include <vector>
#include <limits>
#include <cmath>
#include <stdexcept>

namespace tulpa {

// ---------------------------------------------------------------------------
// Inverse-Wishart via Bartlett.
//   Sigma ~ IW(df, Lambda)  <=>  Sigma^{-1} ~ Wishart(df, Lambda^{-1}).
// Sample the Wishart by Bartlett: Lambda^{-1} = C C'; A lower-triangular with
// A_ii = sqrt(chisq_{df - i + 1}), A_ij ~ N(0,1) for i > j; W = (C A)(C A)';
// then Sigma = W^{-1}. Requires df > p - 1 (a 1x1 block needs only df > 0).
// ---------------------------------------------------------------------------
inline Eigen::MatrixXd rinvwishart(double df, const Eigen::MatrixXd& Lambda) {
    const int p = static_cast<int>(Lambda.rows());
    if (df <= p - 1)
        throw std::runtime_error("inverse-Wishart df must exceed p - 1.");
    Eigen::LLT<Eigen::MatrixXd> lltLam(Lambda);
    if (lltLam.info() != Eigen::Success)
        throw std::runtime_error("inverse-Wishart Lambda not SPD.");
    Eigen::MatrixXd V = lltLam.solve(Eigen::MatrixXd::Identity(p, p));   // Lambda^{-1}
    V = 0.5 * (V + V.transpose());
    Eigen::LLT<Eigen::MatrixXd> lltV(V);
    if (lltV.info() != Eigen::Success)
        throw std::runtime_error("inverse-Wishart V = Lambda^{-1} not SPD.");
    Eigen::MatrixXd C = lltV.matrixL();   // lower; V = C C'

    Eigen::MatrixXd A = Eigen::MatrixXd::Zero(p, p);
    for (int i = 0; i < p; ++i) {
        A(i, i) = std::sqrt(R::rchisq(df - i));   // chisq_{df - (i+1) + 1} = df - i
        for (int j = 0; j < i; ++j) A(i, j) = R::rnorm(0.0, 1.0);
    }
    Eigen::MatrixXd CA = C * A;
    Eigen::MatrixXd W  = CA * CA.transpose();      // Wishart(df, V) = Sigma^{-1}
    W = 0.5 * (W + W.transpose());
    Eigen::LLT<Eigen::MatrixXd> lltW(W);
    if (lltW.info() != Eigen::Success)
        throw std::runtime_error("inverse-Wishart W not SPD.");
    Eigen::MatrixXd S = lltW.solve(Eigen::MatrixXd::Identity(p, p));
    return 0.5 * (S + S.transpose());
}

// Inverse of an SPD matrix via Cholesky.
inline Eigen::MatrixXd spd_inverse(const Eigen::MatrixXd& S) {
    const int n = static_cast<int>(S.rows());
    Eigen::LLT<Eigen::MatrixXd> llt(0.5 * (S + S.transpose()));
    return llt.solve(Eigen::MatrixXd::Identity(n, n));
}

// ---------------------------------------------------------------------------
// Per-block covariance + conjugate prior (mirrors .re_cov_block_layout +
// .re_gibbs_block_prior). full = TRUE -> correlated nc x nc inverse-Wishart
// IW(nu0, Lambda0); full = FALSE -> nc independent scalar inverse-Wisharts
// (== inverse-gamma), shape nu0, per-coordinate scales lambda0.
// ---------------------------------------------------------------------------
struct CovBlock {
    int nc = 1;
    bool full = false;
    int n_groups = 0;
    double nu0 = 0.0;
    Eigen::MatrixXd Lambda0;      // full
    Eigen::VectorXd lambda0;      // diagonal
    // alias[c]: the fixed-effect column whose design equals this block's
    // coefficient-c design column row for row (0-based), or -1. See
    // translate_aliased_block().
    std::vector<int> alias;
};

// Exact conjugate draw of one block's Sigma given its random effects B_m
// (G_m x nc). Port of .re_gibbs_draw_sigma.
inline Eigen::MatrixXd draw_block_sigma(const Eigen::MatrixXd& B_m,
                                        const CovBlock& bl) {
    const int G  = static_cast<int>(B_m.rows());
    const int nc = bl.nc;
    if (bl.full) {
        Eigen::MatrixXd Lam = bl.Lambda0 + B_m.transpose() * B_m;   // + sum_g b b'
        return rinvwishart(bl.nu0 + G, Lam);
    }
    Eigen::MatrixXd S = Eigen::MatrixXd::Zero(nc, nc);
    for (int i = 0; i < nc; ++i) {
        Eigen::MatrixXd Lam1(1, 1);
        Lam1(0, 0) = bl.lambda0(i) + B_m.col(i).squaredNorm();
        S(i, i) = rinvwishart(bl.nu0 + G, Lam1)(0, 0);
    }
    return S;
}

// ---------------------------------------------------------------------------
// Log densities of the joint target the sweep samples, on the natural Sigma
// scale the conjugate draw above targets. Normalizing constants included, so a
// recorded value is the log joint density itself rather than a difference.
// ---------------------------------------------------------------------------

// log IW(S; nu, Lambda) = (nu/2) log|Lambda| - (nu p / 2) log 2 - log Gamma_p(nu/2)
//                         - ((nu + p + 1)/2) log|S| - tr(Lambda S^-1) / 2.
inline double log_invwishart_density(const Eigen::MatrixXd& S, double nu,
                                     const Eigen::MatrixXd& Lambda) {
    const int p = static_cast<int>(S.rows());
    Eigen::LLT<Eigen::MatrixXd> lS(0.5 * (S + S.transpose()));
    Eigen::LLT<Eigen::MatrixXd> lL(0.5 * (Lambda + Lambda.transpose()));
    if (lS.info() != Eigen::Success || lL.info() != Eigen::Success)
        return -std::numeric_limits<double>::infinity();
    double logdet_S = 0.0, logdet_L = 0.0;
    for (int i = 0; i < p; ++i) {
        logdet_S += 2.0 * std::log(lS.matrixLLT()(i, i));
        logdet_L += 2.0 * std::log(lL.matrixLLT()(i, i));
    }
    double log_gamma_p = 0.25 * p * (p - 1) * std::log(M_PI);
    for (int j = 1; j <= p; ++j) log_gamma_p += R::lgammafn(0.5 * (nu + 1 - j));
    const double tr = (lS.solve(Lambda)).trace();
    return 0.5 * nu * logdet_L - 0.5 * nu * p * M_LN2 - log_gamma_p
         - 0.5 * (nu + p + 1) * logdet_S - 0.5 * tr;
}

// The prior draw_block_sigma is conjugate to: one matrix inverse-Wishart for a
// full block, nc independent scalar inverse-Wisharts on the diagonal otherwise.
inline double log_block_sigma_prior(const Eigen::MatrixXd& Sigma,
                                    const CovBlock& bl) {
    if (bl.full) return log_invwishart_density(Sigma, bl.nu0, bl.Lambda0);
    double lp = 0.0;
    for (int i = 0; i < bl.nc; ++i) {
        lp += log_invwishart_density(Eigen::MatrixXd::Constant(1, 1, Sigma(i, i)),
                                     bl.nu0,
                                     Eigen::MatrixXd::Constant(1, 1, bl.lambda0(i)));
    }
    return lp;
}

// sum_g log N(b_g; 0, Sigma) over the rows of B (G x nc).
inline double log_re_gaussian(const Eigen::MatrixXd& B, const Eigen::MatrixXd& Sigma) {
    const int nc = static_cast<int>(Sigma.rows());
    Eigen::LLT<Eigen::MatrixXd> llt(0.5 * (Sigma + Sigma.transpose()));
    if (llt.info() != Eigen::Success) return -std::numeric_limits<double>::infinity();
    double half_logdet = 0.0;
    for (int i = 0; i < nc; ++i) half_logdet += std::log(llt.matrixLLT()(i, i));
    double lp = 0.0;
    for (int g = 0; g < B.rows(); ++g) {
        const Eigen::VectorXd w =
            llt.matrixL().solve(Eigen::VectorXd(B.row(g).transpose()));
        lp += -0.5 * nc * std::log(2.0 * M_PI) - half_logdet - 0.5 * w.squaredNorm();
    }
    return lp;
}

// The Gaussian prior on one fixed effect, N(mean, sd^2): its log density, its
// gradient and its curvature `prec`. An infinite sd is the flat prior
// (`beta_prior$sd = Inf`), which contributes nothing to any of the three; read
// as a normal density it is -Inf everywhere, so every move on beta would compare
// -Inf with -Inf and be refused.
struct BetaPriorTerm {
    double lp = 0.0, grad = 0.0, prec = 0.0;
};

inline BetaPriorTerm beta_prior_term(double x, double mean, double sd) {
    BetaPriorTerm t;
    if (!std::isfinite(sd)) return t;
    t.prec = 1.0 / (sd * sd);
    t.lp   = R::dnorm(x, mean, sd, 1);
    t.grad = -(x - mean) * t.prec;
    return t;
}

// sum_j log N(beta_j; mean_j, sd_j^2) over the coefficients with a proper prior.
inline double beta_log_prior(const Eigen::VectorXd& beta, const Eigen::VectorXd& mean,
                             const Eigen::VectorXd& sd) {
    double lp = 0.0;
    for (int j = 0; j < beta.size(); ++j)
        lp += beta_prior_term(beta(j), mean(j), sd(j)).lp;
    return lp;
}

// ---------------------------------------------------------------------------
// Exact draw along the direction the likelihood cannot see.
//
// Where a block's coefficient-c design column equals fixed-effect column j (the
// intercept of a (1 | g) term against the model intercept, x in (1 + x | g)
// against the fixed slope), eta is unchanged by beta_j += d, b_{g,c} -= d for
// every group g. The data never resolve that ridge: only the RE prior and the
// beta prior do, so the one-block-at-a-time random walks above cross it at the
// rate of the narrow conditional step, and the fixed-effect chain barely moves
// -- bulk ESS 2 to 20 of 2000 on the intercept of a gaussian (1 + x | g), with
// lag-1 autocorrelation 0.995 (gcol33/tulpa#875). The translation is a group
// move with unit Jacobian and a Lebesgue Haar measure, so drawing d from its
// full conditional pi(T_d(state)) leaves the target invariant (Liu & Sabatti
// 2000). With the likelihood constant along it, that conditional is Gaussian:
//   log pi(d) = -0.5 sum_g (b_g - P d)' Q (b_g - P d)
//               -0.5 sum_i (beta_{j_i} + d_i - m_i)^2 / s_i^2 + const,
// precision  G P'QP + diag(1 / s^2)  and linear term
// P'Q sum_g b_g - (beta_A - m_A) / s^2, where P selects the aliased
// coefficients. One joint draw per block, every aliased coefficient at once.
//
// A term that enters several linear predictors is aliased to one fixed effect
// in each (the intercept of every predictor against a shared (1 | g)), and the
// translation moves all of them by the same d: `alias[c]` lists the entries of
// `beta` coefficient c is aliased to, empty where it is aliased to none. Each
// listed entry adds its own prior term, so the precision gains sum_k 1 / s_k^2
// and the linear term loses sum_k (beta_k - m_k) / s_k^2.
// ---------------------------------------------------------------------------
inline bool translate_aliased_block(Eigen::MatrixXd& B_m, Eigen::VectorXd& beta,
                                    const Eigen::MatrixXd& Q_m,
                                    const std::vector<std::vector<int>>& alias,
                                    const Eigen::VectorXd& prior_mean,
                                    const Eigen::VectorXd& prior_sd) {
    std::vector<int> cs;
    for (int c = 0; c < static_cast<int>(alias.size()); ++c)
        if (!alias[c].empty()) cs.push_back(c);
    const int a = static_cast<int>(cs.size());
    if (a == 0) return false;
    const double G = static_cast<double>(B_m.rows());
    const Eigen::VectorXd Qb = Q_m * Eigen::VectorXd(B_m.colwise().sum().transpose());

    Eigen::MatrixXd Lam(a, a);
    Eigen::VectorXd h(a);
    for (int i = 0; i < a; ++i) {
        for (int k = 0; k < a; ++k) Lam(i, k) = G * Q_m(cs[i], cs[k]);
        h(i) = Qb(cs[i]);
        for (int j : alias[cs[i]]) {
            const double prec = beta_prior_term(beta(j), prior_mean(j), prior_sd(j)).prec;
            Lam(i, i) += prec;
            h(i) -= prec * (beta(j) - prior_mean(j));
        }
    }
    Eigen::LLT<Eigen::MatrixXd> llt(0.5 * (Lam + Lam.transpose()));
    if (llt.info() != Eigen::Success) return false;
    Eigen::VectorXd z(a);
    for (int i = 0; i < a; ++i) z(i) = R::rnorm(0.0, 1.0);
    // d = Lam^-1 h + L^-T z, with Lam = L L'.
    const Eigen::VectorXd d = llt.solve(h) + llt.matrixU().solve(z);
    for (int i = 0; i < a; ++i) {
        for (int j : alias[cs[i]]) beta(j) += d(i);
        B_m.col(cs[i]).array() -= d(i);
    }
    return true;
}

// The same draw for a term aliased to at most one fixed effect per coefficient
// (`alias[c]` the entry of `beta`, -1 for none).
inline bool translate_aliased_block(Eigen::MatrixXd& B_m, Eigen::VectorXd& beta,
                                    const Eigen::MatrixXd& Q_m,
                                    const std::vector<int>& alias,
                                    const Eigen::VectorXd& prior_mean,
                                    const Eigen::VectorXd& prior_sd) {
    std::vector<std::vector<int>> lists(alias.size());
    for (size_t c = 0; c < alias.size(); ++c)
        if (alias[c] >= 0) lists[c].push_back(alias[c]);
    return translate_aliased_block(B_m, beta, Q_m, lists, prior_mean, prior_sd);
}

// ---------------------------------------------------------------------------
// Sweep configuration / recorded output.
// ---------------------------------------------------------------------------
struct GibbsConfig {
    int n_iter   = 2000;
    int n_burnin = 1000;
    int thin     = 1;
    Eigen::VectorXd beta_prior_mean;   // length p
    Eigen::VectorXd beta_prior_sd;     // length p
};

struct GibbsOutput {
    int n_kept = 0;
    Eigen::MatrixXd beta_draws;                              // n_kept x p
    std::vector<std::vector<Eigen::MatrixXd>> Sigma_draws;   // [k][m]
    // Random effects per recorded sweep, n_kept x sum_m (G_m * nc_m), flattened
    // block-major then group then coefficient -- the order the compacted latent
    // mode and the R-side RE labels both use, so one column is one (term, group,
    // coefficient) throughout. Row-aligned with beta_draws: a row is one joint
    // (beta, b) state of the sweep, which is the exact per-group posterior.
    Eigen::MatrixXd re_draws;
    // log p(y, beta, {b_m}, {Sigma_m}) at each recorded state: the data
    // log-likelihood, the Gaussian beta prior (a flat coefficient adds no
    // term, so the value is then known up to a constant), the Gaussian RE
    // densities and the conjugate Sigma prior, with Sigma on its natural scale.
    Eigen::VectorXd log_joint;
    double accept_beta = 0.0;
    double accept_beta_newton = 0.0;   // Newton-step move
    double accept_b    = 0.0;
};

// The Laplace approximation of log p(beta | b, Sigma, y) at one point: the
// value `lp`, the Newton mean beta + P^-1 g, the factor of P = L L' and
// log|L|. `ok` is false where P is not positive definite or a value is not
// finite.
struct BetaNewtonStep {
    double lp = 0.0;
    Eigen::VectorXd mean;
    Eigen::LLT<Eigen::MatrixXd> llt;
    double half_logdet = 0.0;
    bool ok = false;
    // log N(x; mean, P^-1) up to the constant shared by both directions.
    double log_q(const Eigen::VectorXd& x) const {
        const Eigen::VectorXd r = llt.matrixU() * (x - mean);
        return half_logdet - 0.5 * r.squaredNorm();
    }
};

// ---------------------------------------------------------------------------
// The driver. oracles[m] owns block m's design (Z_m, group map) and the shared
// X; all blocks span the same n observations. b0[m] / Lg0[m] / Sigma0[m] are the
// per-block initial RE, per-group proposal Cholesky factors and initial Sigma;
// beta0 / L_beta the initial fixed effects and their proposal Cholesky.
// ---------------------------------------------------------------------------
inline GibbsOutput run_glmm_gibbs(
        std::vector<SingleArmGLMMOracle*>& oracles,
        const std::vector<CovBlock>& blocks,
        const std::vector<Eigen::MatrixXd>& b0,
        const std::vector<std::vector<Eigen::MatrixXd>>& Lg0,
        const std::vector<Eigen::MatrixXd>& Sigma0,
        const Eigen::VectorXd& beta0,
        const Eigen::MatrixXd& L_beta,
        const GibbsConfig& cfg) {

    const int M = static_cast<int>(blocks.size());
    const int p = static_cast<int>(beta0.size());
    const int n = static_cast<int>(oracles[0]->X.rows());

    Eigen::VectorXd beta = beta0;

    // Per-block RE state, proposal shapes, precisions, adapted scales.
    std::vector<Eigen::MatrixXd> B = b0;
    std::vector<std::vector<Eigen::MatrixXd>> L_g = Lg0;
    std::vector<Eigen::MatrixXd> Q(M);
    std::vector<Eigen::MatrixXd> Sigma_cur = Sigma0;
    std::vector<double> s_b(M), tgt_b(M);
    for (int m = 0; m < M; ++m) {
        Q[m]     = spd_inverse(Sigma0[m]);
        s_b[m]   = rw_init_scale(blocks[m].nc);
        tgt_b[m] = rw_target_accept(blocks[m].nc);
    }

    double s_beta   = rw_init_scale(p);
    double tgt_beta = rw_target_accept(p);

    // Shared linear predictor bookkeeping: re_contrib[m] is block m's per-obs RE
    // contribution; re_total their sum. offset for block m is re_total minus its
    // own contribution (the other blocks, held fixed).
    std::vector<Eigen::VectorXd> re_contrib(M);
    Eigen::VectorXd re_total = Eigen::VectorXd::Zero(n);
    for (int m = 0; m < M; ++m) {
        oracles[m]->re_contribution(B[m], re_contrib[m]);
        re_total += re_contrib[m];
    }
    for (int m = 0; m < M; ++m) oracles[m]->rebind(beta.data());

    auto push_offset = [&](int m) {
        Eigen::VectorXd off = re_total - re_contrib[m];
        oracles[m]->set_offset(off.data());
    };

    const int n_sweep = cfg.n_burnin + cfg.n_iter;
    const int thin    = std::max(1, cfg.thin);
    std::vector<char> keep(n_sweep, 0);
    for (int s = cfg.n_burnin; s < n_sweep; s += thin) keep[s] = 1;
    int n_kept = 0;
    for (int s = 0; s < n_sweep; ++s) if (keep[s]) ++n_kept;

    int n_re = 0;
    for (int m = 0; m < M; ++m) n_re += blocks[m].n_groups * blocks[m].nc;

    GibbsOutput out;
    out.n_kept = n_kept;
    out.beta_draws.resize(n_kept, p);
    out.Sigma_draws.assign(n_kept, std::vector<Eigen::MatrixXd>(M));
    out.re_draws.resize(n_kept, n_re);
    out.log_joint.resize(n_kept);

    long acc_beta_rec = 0, acc_b_rec = 0, n_b_rec = 0;
    int kept = 0;

    long acc_newton_rec = 0;

    for (int sweep = 1; sweep <= n_sweep; ++sweep) {
        const bool adapting  = sweep <= cfg.n_burnin;
        const double gamma_t = rw_adapt_gain(sweep);

        // --- beta | b, Sigma : RW Metropolis --------------------------------
        // Total data log-lik via block 0's group partition (offset carries the
        // other blocks' RE; X beta via rebind), plus the Gaussian beta prior.
        push_offset(0);
        auto beta_loglik = [&](const Eigen::VectorXd& bvec) -> double {
            oracles[0]->rebind(bvec.data());
            return oracles[0]->theta_loglik(B[0], nullptr, nullptr)
                 + beta_log_prior(bvec, cfg.beta_prior_mean, cfg.beta_prior_sd);
        };
        auto beta_newton_step = [&](const Eigen::VectorXd& bvec) {
            BetaNewtonStep st;
            oracles[0]->rebind(bvec.data());
            Eigen::VectorXd gr;
            Eigen::MatrixXd P;
            double lp = oracles[0]->theta_loglik(B[0], &gr, &P);
            for (int j = 0; j < p; ++j) {
                const BetaPriorTerm pr = beta_prior_term(
                    bvec(j), cfg.beta_prior_mean(j), cfg.beta_prior_sd(j));
                lp += pr.lp;
                gr(j) += pr.grad;
                P(j, j) += pr.prec;
            }
            if (!std::isfinite(lp) || !gr.allFinite() || !P.allFinite()) return st;
            st.llt.compute(P);
            if (st.llt.info() != Eigen::Success) return st;
            st.lp = lp;
            st.mean = bvec + st.llt.solve(gr);
            st.half_logdet =
                st.llt.matrixLLT().diagonal().array().log().sum();
            st.ok = st.mean.allFinite() && std::isfinite(st.half_logdet);
            return st;
        };

        double ll_cur = beta_loglik(beta);
        Eigen::VectorXd z(p);
        for (int j = 0; j < p; ++j) z(j) = R::rnorm(0.0, 1.0);
        Eigen::VectorXd beta_prop = beta + s_beta * (L_beta * z);
        double ll_prop = beta_loglik(beta_prop);
        const bool acc_beta = rw_accept(ll_prop - ll_cur);
        if (acc_beta) beta = beta_prop;
        for (int m = 0; m < M; ++m) oracles[m]->rebind(beta.data());
        if (adapting)
            s_beta = rw_adapt_scale(s_beta, gamma_t, acc_beta ? 1.0 : 0.0,
                                    tgt_beta);

        // --- beta | b, Sigma : Newton-step Metropolis -----------------------
        // A point whose negative Hessian is not positive definite proposes
        // nothing from there and cannot be proposed to (its reverse density
        // does not exist), so the move is reversible on its own.
        bool acc_newton = false;
        {
            const BetaNewtonStep cur = beta_newton_step(beta);
            if (cur.ok) {
                Eigen::VectorXd zn(p);
                for (int j = 0; j < p; ++j) zn(j) = R::rnorm(0.0, 1.0);
                const Eigen::VectorXd prop =
                    cur.mean + cur.llt.matrixU().solve(zn);
                const BetaNewtonStep nxt = beta_newton_step(prop);
                if (nxt.ok) {
                    const double log_ratio = nxt.lp + nxt.log_q(beta)
                                             - cur.lp - cur.log_q(prop);
                    if (rw_accept(log_ratio)) {
                        beta = prop;
                        acc_newton = true;
                    }
                }
            }
            for (int m = 0; m < M; ++m) oracles[m]->rebind(beta.data());
        }

        // --- b_{m,g} | beta, Sigma : per-(block, group) RW Metropolis -------
        long n_acc_b = 0, n_prop_b = 0;
        for (int m = 0; m < M; ++m) {
            const int nc = blocks[m].nc;
            const int G  = blocks[m].n_groups;
            push_offset(m);
            const Eigen::MatrixXd& Qm = Q[m];
            std::vector<double> g(nc), h((std::size_t)nc * nc);
            long acc_m = 0;
            double logL_cur, logL_prop;
            for (int gg = 0; gg < G; ++gg) {
                Eigen::VectorXd bg = B[m].row(gg).transpose();
                oracles[m]->grad_hess(gg, bg.data(), logL_cur, g.data(), h.data());
                const double ll_g_cur = logL_cur - 0.5 * (bg.transpose() * Qm * bg)(0, 0);

                Eigen::VectorXd zz(nc);
                for (int c = 0; c < nc; ++c) zz(c) = R::rnorm(0.0, 1.0);
                Eigen::VectorXd bg_prop = bg + s_b[m] * (L_g[m][gg] * zz);

                oracles[m]->grad_hess(gg, bg_prop.data(), logL_prop, g.data(), h.data());
                const double ll_g_prop = logL_prop
                                  - 0.5 * (bg_prop.transpose() * Qm * bg_prop)(0, 0);

                if (rw_accept(ll_g_prop - ll_g_cur)) {
                    B[m].row(gg) = bg_prop.transpose();
                    ++acc_m;
                }
            }
            // Refresh this block's contribution and the running total.
            Eigen::VectorXd nc_contrib;
            oracles[m]->re_contribution(B[m], nc_contrib);
            re_total += nc_contrib - re_contrib[m];
            re_contrib[m] = nc_contrib;
            if (adapting)
                s_b[m] = rw_adapt_scale(s_b[m], gamma_t,
                                        static_cast<double>(acc_m) / G, tgt_b[m]);
            n_acc_b  += acc_m;
            n_prop_b += G;

            // Translation along the ridge the likelihood cannot see. eta is
            // unchanged, so only the bookkeeping moves: the rebound beta and
            // this block's contribution.
            if (translate_aliased_block(B[m], beta, Qm, blocks[m].alias,
                                        cfg.beta_prior_mean, cfg.beta_prior_sd)) {
                for (int mm = 0; mm < M; ++mm) oracles[mm]->rebind(beta.data());
                oracles[m]->re_contribution(B[m], nc_contrib);
                re_total += nc_contrib - re_contrib[m];
                re_contrib[m] = nc_contrib;
            }
        }

        // --- Sigma_m | b_m : exact conjugate draw per block -----------------
        for (int m = 0; m < M; ++m) {
            Sigma_cur[m] = draw_block_sigma(B[m], blocks[m]);
            Q[m]         = spd_inverse(Sigma_cur[m]);
        }

        // --- record ----------------------------------------------------------
        if (!adapting && keep[sweep - 1]) {
            out.beta_draws.row(kept) = beta.transpose();
            for (int m = 0; m < M; ++m) out.Sigma_draws[kept][m] = Sigma_cur[m];
            int col = 0;
            for (int m = 0; m < M; ++m) {
                for (int g = 0; g < blocks[m].n_groups; ++g)
                    for (int c = 0; c < blocks[m].nc; ++c)
                        out.re_draws(kept, col++) = B[m](g, c);
            }
            push_offset(0);
            double lj = 0.0, ll_g = 0.0;
            for (int g = 0; g < blocks[0].n_groups; ++g) {
                Eigen::VectorXd bg = B[0].row(g).transpose();
                oracles[0]->node_ll(g, bg.data(), 1, &ll_g);
                lj += ll_g;
            }
            lj += beta_log_prior(beta, cfg.beta_prior_mean, cfg.beta_prior_sd);
            for (int m = 0; m < M; ++m) {
                lj += log_re_gaussian(B[m], Sigma_cur[m])
                    + log_block_sigma_prior(Sigma_cur[m], blocks[m]);
            }
            out.log_joint(kept) = lj;
            acc_beta_rec += acc_beta ? 1 : 0;
            acc_newton_rec += acc_newton ? 1 : 0;
            acc_b_rec    += n_acc_b;
            n_b_rec      += n_prop_b;
            ++kept;
        }
    }

    // Both rates are counted over the RECORDED draws, not over every
    // post-warmup proposal, so at thin > 1 they rest on one sweep in `thin`.
    // The estimator is unbiased either way and the rate reported belongs to the
    // draws returned; the cost is variance, which is why a rate far from the
    // Roberts-Rosenthal target at a large `thin` is worth re-reading at
    // thin = 1.
    out.accept_beta = (n_kept > 0) ? static_cast<double>(acc_beta_rec) / n_kept : 0.0;
    out.accept_beta_newton =
        (n_kept > 0) ? static_cast<double>(acc_newton_rec) / n_kept : 0.0;
    out.accept_b    = (n_b_rec > 0) ? static_cast<double>(acc_b_rec) / n_b_rec
                                    : std::numeric_limits<double>::quiet_NaN();
    return out;
}

} // namespace tulpa

#endif // TULPA_RE_COV_GIBBS_SWEEP_H
