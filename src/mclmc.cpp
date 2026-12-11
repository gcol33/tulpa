// mclmc.cpp
// Defines the MCLMC / MAMCLMC samplers declared in mclmc.h and
// mclmc_modeldata.h.

#include "mclmc.h"
#include "mclmc_modeldata.h"
#include <Rcpp.h>
#include <utility>

namespace tulpa {

namespace mclmc_detail {

using LogProbGrad = std::function<double(const std::vector<double>&,
                                         std::vector<double>&)>;

// The state both samplers advance: the position, its momentum and gradient,
// and one leapfrog trajectory proposed from it. The two samplers differ only
// in what they do with a proposal and in how they adapt the step size.
struct Chain {
    const LogProbGrad& log_prob_grad;
    int dim;
    int L;
    std::vector<double> mass, inv_mass;
    std::vector<double> q, p, grad;
    std::vector<double> q_prop, p_prop, grad_prop;
    double lp = 0.0, lp_prop = 0.0;
    double H_old = 0.0, H_new = 0.0;
    long long n_grad_evals = 0;
    std::mt19937 rng;
    MCLMCResult result;

    Chain(const LogProbGrad& log_prob_grad_, const std::vector<double>& init,
          int dim_, int n_iter, int L_, const std::vector<double>& mass_diag,
          unsigned int seed)
        : log_prob_grad(log_prob_grad_), dim(dim_), L(L_), rng(seed) {
        if (dim < 1) {
            throw std::invalid_argument(
                "tulpa MCLMC: dim must be at least 1, got " + std::to_string(dim) + ".");
        }
        if (static_cast<int>(init.size()) != dim) {
            throw std::invalid_argument(
                "tulpa MCLMC: init has " + std::to_string(init.size()) +
                " entries but dim is " + std::to_string(dim) + ".");
        }
        setup_mass(dim, mass_diag, mass, inv_mass);
        if (L <= 0) {
            // sqrt(d) alone gives one leapfrog step per trajectory at d = 1,
            // too few to explore in low dimension.
            L = std::max(5, static_cast<int>(std::sqrt(static_cast<double>(dim))));
        }
        q.assign(init.begin(), init.end());
        p.resize(dim);
        grad.assign(dim, 0.0);
        q_prop.resize(dim);
        p_prop.resize(dim);
        grad_prop.resize(dim);
        lp = log_prob_grad(q, grad);
        n_grad_evals = 1;
        init_momentum(p, mass, inv_mass, dim, rng);
        result.draws.reserve(n_iter);
        result.lp.reserve(n_iter);
    }

    // L leapfrog steps from the current state at step size `eps`.
    void propose(double eps) {
        q_prop = q;
        p_prop = p;
        grad_prop = grad;
        lp_prop = lp;
        H_old = -lp + kinetic_energy(p_prop, inv_mass, dim);
        for (int step = 0; step < L; step++) {
            lp_prop = leapfrog_step(q_prop, p_prop, grad_prop, inv_mass, eps,
                                    dim, log_prob_grad);
            n_grad_evals++;
        }
        H_new = -lp_prop + kinetic_energy(p_prop, inv_mass, dim);
    }

    bool diverged() const {
        return !std::isfinite(lp_prop) || !std::isfinite(H_new) ||
               std::abs(H_new - H_old) > kDivergenceThresh;
    }

    void accept() {
        q = q_prop;
        p = p_prop;
        grad = grad_prop;
        lp = lp_prop;
    }

    // Langevin refresh of the momentum, which leaves p ~ N(0, mass) invariant.
    // The momentum is not projected back onto the energy shell: leapfrog does
    // not conserve the shell, and projecting would bias the position marginal.
    void refresh() { partial_refresh(p, mass, kTrajectoryRefresh, dim, rng); }

    void store() {
        result.draws.push_back(q);
        result.lp.push_back(lp);
    }

    MCLMCResult finish(double accept_rate, double step_size, int n_divergences) {
        result.accept_rate = accept_rate;
        result.step_size_final = step_size;
        result.L_final = static_cast<double>(L);
        result.n_grad_evals = n_grad_evals;
        result.n_divergences = n_divergences;
        return std::move(result);
    }
};

}  // namespace mclmc_detail

MCLMCResult mclmc_sample(
    const std::function<double(const std::vector<double>&,
                               std::vector<double>&)>& log_prob_grad,
    const std::vector<double>& init,
    int dim,
    int n_iter,
    int n_warmup,
    double step_size,
    int L,
    const std::vector<double>& mass_diag,
    unsigned int seed) {
    using namespace mclmc_detail;

    Chain chain(log_prob_grad, init, dim, n_iter, L, mass_diag, seed);
    const bool adapt_eps = (step_size <= 0.0);
    if (adapt_eps) {
        // Every trajectory is accepted, so the starting step can be large.
        step_size = 0.5 / std::pow(static_cast<double>(dim), 0.25);
    }

    const int total_iter = n_warmup + n_iter;
    int n_divergences = 0;
    double smoothed_error_ratio = kTargetEnergyRatio;
    double eps_div_min = std::numeric_limits<double>::infinity();

    for (int iter = 1; iter <= total_iter; iter++) {
        const bool warmup = (iter <= n_warmup);
        const double eps = step_size;

        chain.propose(eps);
        const double energy_error = std::abs(chain.H_new - chain.H_old);
        const bool diverged = chain.diverged();

        if (diverged) {
            n_divergences++;
            // The diverging step size caps every later one, and the step is
            // halved at once.
            if (eps < eps_div_min) eps_div_min = eps;
            step_size = std::max(kEpsMin, 0.5 * step_size);
            // A fresh momentum lets the chain leave the diverged state.
            init_momentum(chain.p, chain.mass, chain.inv_mass, dim, chain.rng);
        } else {
            chain.accept();
        }

        chain.refresh();

        // The leapfrog energy error scales as eps^3, so the step moves by
        // (target / observed)^(1/3) towards the target.
        if (warmup && adapt_eps && !diverged) {
            double observed_ratio = energy_error / static_cast<double>(dim);
            smoothed_error_ratio = kSmoothAlpha * observed_ratio
                                 + (1.0 - kSmoothAlpha) * smoothed_error_ratio;
            if (iter > 10) {
                double ratio = kTargetEnergyRatio / (smoothed_error_ratio + 1e-10);
                double factor = std::pow(std::max(0.2, std::min(ratio, 3.0)),
                                         1.0 / 3.0);
                step_size *= factor;
                step_size = std::max(kEpsMin, std::min(step_size, kEpsMax));
                if (std::isfinite(eps_div_min)) {
                    step_size = std::min(step_size, 0.7 * eps_div_min);
                }
            }
        }

        if (!warmup) chain.store();
    }

    // The unadjusted sampler reports the share of non-divergent trajectories.
    return chain.finish(static_cast<double>(total_iter - n_divergences)
                            / static_cast<double>(total_iter),
                        step_size, n_divergences);
}

MCLMCResult mamclmc_sample(
    const std::function<double(const std::vector<double>&,
                               std::vector<double>&)>& log_prob_grad,
    const std::vector<double>& init,
    int dim,
    int n_iter,
    int n_warmup,
    double step_size,
    int L,
    const std::vector<double>& mass_diag,
    unsigned int seed) {
    using namespace mclmc_detail;

    Chain chain(log_prob_grad, init, dim, n_iter, L, mass_diag, seed);
    const bool adapt_eps = (step_size <= 0.0);
    if (adapt_eps) {
        step_size = 0.3 / std::pow(static_cast<double>(dim), 0.25);
    }
    std::uniform_real_distribution<double> uniform(0.0, 1.0);

    DualAverage da(step_size);
    const double target_accept = 0.9;

    const int total_iter = n_warmup + n_iter;
    int n_accept = 0;
    int n_post_warmup = 0;
    int n_divergences = 0;

    for (int iter = 1; iter <= total_iter; iter++) {
        const bool warmup = (iter <= n_warmup);
        const double eps = warmup ? da.eps() : step_size;

        chain.propose(eps);
        if (chain.diverged()) n_divergences++;

        double log_accept_prob = -(chain.H_new - chain.H_old);
        if (!std::isfinite(log_accept_prob)) log_accept_prob = -1e300;
        log_accept_prob = std::min(log_accept_prob, 0.0);
        const double accept_prob = std::exp(log_accept_prob);

        const bool accepted = (uniform(chain.rng) < accept_prob);
        if (accepted) {
            chain.accept();
        } else {
            // Generalized-HMC / partial-refresh reversibility (Horowitz 1991;
            // Neal 2011, sec. 5.3): flip the momentum on rejection so the
            // leapfrog proposal followed by the Langevin refresh leaves the
            // canonical distribution invariant.
            for (int i = 0; i < dim; i++) chain.p[i] = -chain.p[i];
        }

        chain.refresh();

        if (warmup && adapt_eps) {
            da.update(target_accept - accept_prob, iter);
            step_size = da.eps_bar();
        }

        if (!warmup) {
            chain.store();
            if (accepted) n_accept++;
            n_post_warmup++;
        }
    }

    return chain.finish(n_post_warmup > 0
                            ? static_cast<double>(n_accept) / n_post_warmup : 0.0,
                        step_size, n_divergences);
}

} // namespace tulpa

namespace tulpa_mclmc {

MCLMCFitResult run_mclmc_sampler(
    const std::vector<double>& init_params,
    const ModelData& data,
    const ParamLayout& layout,
    const MCLMCConfig& config
) {
    MCLMCFitResult out;
    out.success = true;

    int n_params = static_cast<int>(init_params.size());

    // Sanity check: initial log-posterior must be finite.
    double lp0 = compute_log_post(init_params, data, layout);
    if (!std::isfinite(lp0)) {
        out.success = false;
        out.error_msg = "Initial log-posterior is not finite";
        out.samples.resize(0, n_params);
        return out;
    }

    if (config.verbose) {
        Rcpp::Rcout << "Running "
                    << (config.adjusted ? "MAMCLMC" : "MCLMC")
                    << " sampler...\n"
                    << "  Parameters: " << n_params << "\n"
                    << "  Initial step size: " << config.step_size
                    << (config.step_size <= 0.0 ? " (adapt)" : "") << "\n"
                    << "  Leapfrog steps L: " << config.L
                    << (config.L <= 0 ? " (auto)" : "") << "\n"
                    << "  Iterations: " << config.n_iter
                    << " (warmup: " << config.n_warmup << ")\n";
    }

    // log_prob_grad closure: fills `grad` with d(log_post)/dq and returns
    // log_post(q). Mirrors the SGHMC pattern (compute_gradient followed by
    // compute_log_post), reusing the existing tulpa_hmc machinery — no
    // duplicate gradient logic.
    auto log_prob_grad = [&](const std::vector<double>& q,
                             std::vector<double>& grad) -> double {
        double lp = 0.0;
        // Fused: compute_gradient writes log_post into lp via log_post_out.
        compute_gradient(q, data, layout, grad, &lp);
        return lp;
    };

    tulpa::MCLMCResult res;
    try {
        if (config.adjusted) {
            res = tulpa::mamclmc_sample(
                log_prob_grad, init_params, n_params,
                config.n_iter, config.n_warmup,
                config.step_size, config.L,
                config.mass_diag, config.seed);
        } else {
            res = tulpa::mclmc_sample(
                log_prob_grad, init_params, n_params,
                config.n_iter, config.n_warmup,
                config.step_size, config.L,
                config.mass_diag, config.seed);
        }
    } catch (const std::exception& e) {
        out.success = false;
        out.error_msg = std::string("MCLMC sampler threw: ") + e.what();
        out.samples.resize(0, n_params);
        return out;
    }

    int n_save = static_cast<int>(res.draws.size());
    out.samples.resize(n_save, n_params);
    for (int i = 0; i < n_save; i++) {
        const std::vector<double>& row = res.draws[i];
        for (int j = 0; j < n_params; j++) {
            out.samples(i, j) = row[j];
        }
    }
    out.log_lik = std::move(res.lp);

    // No per-iteration eps history is exposed by mclmc_sample / mamclmc_sample
    // (only the final adapted step size). Surface that as a single-element
    // history so the SGSamplerShimResult shape can carry it through.
    out.epsilon_history.assign(1, res.step_size_final);

    if (config.verbose) {
        Rcpp::Rcout << (config.adjusted ? "MAMCLMC" : "MCLMC")
                    << " complete. Final eps: " << res.step_size_final
                    << " accept_rate: " << res.accept_rate
                    << " divergences: " << res.n_divergences << "\n";
    }

    return out;
}

} // namespace tulpa_mclmc
