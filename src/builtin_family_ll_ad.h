// builtin_family_ll_ad.h
// Autodiff-templated per-observation log-likelihood for the built-in GLM
// families, so the ModelData sampler kernels get an analytic reverse-mode
// gradient through the full latent vector (fixed effects + RE + spatial +
// temporal) instead of the numerical fallback. The double path's value still
// comes from builtin_family_ll_double (laplace_builtin_family_spec.h); this
// header supplies spec.ll_arena, which differs from that value only by an
// eta-independent constant (the combinatorial / normalising terms), so the
// gradient stays consistent with the Hamiltonian's potential.
//
// Coverage: the default-link families whose log-density is a clean, AD-friendly
// closed form built from the templated primitives in autodiff_utils.h --
// gaussian (identity), poisson (log), binomial (logit), neg_binomial_2 (log),
// neg_binomial_1 (log), gamma (log), inverse_gaussian (log), lognormal
// (identity), t (identity), truncated_poisson (log),
// truncated_neg_binomial_2 (log), beta (logit) and beta_binomial (logit).
// builtin_family_has_ad() is the list that decides; this one follows it.
// Each branch is the full log-density, so its value matches
// builtin_family_ll_double exactly (not merely up to an eta-independent
// constant). builtin_family_has_ad() gates which families set the AD callbacks;
// any other family (or non-default link, e.g. binomial_probit -- the link suffix
// is part of the family string) keeps ll_arena null and falls back to
// the numerical gradient.

#ifndef TULPA_BUILTIN_FAMILY_LL_AD_H
#define TULPA_BUILTIN_FAMILY_LL_AD_H

#include "tulpa/likelihood.h"
#include "tulpa_stop.h"
#include "tulpa/model_data.h"
#include "tulpa/param_layout.h"
#include "laplace_builtin_family_spec.h"  // BuiltinFamilyResponse
#include "autodiff_utils.h"               // tulpa::math templated densities
#include "builtin_family_zi.h"            // tulpa::zi mixture (shared with Laplace)
#include "tulpa/types.h"                  // ZIType
#include <Rcpp.h>
#include <cmath>
#include <string>
#include <vector>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

namespace tulpa {

// Whether the AD likelihood below covers this family (exact, default-link
// only). The ladder dispatches on ad_family_kind, so that classification IS the
// coverage list -- a second list beside it is how the gate and the branches
// fall out of step.
inline bool builtin_family_has_ad(const std::string& family) {
    return ad_family_kind(family) != AdFamily::UNRESOLVED;
}

inline void builtin_gaussian_weights_arena(
    int i, const arena::Var* eta, const arena::Var& logit_zi, const arena::Var& logit_oi,
    const std::vector<arena::Var>&, const ModelData& data,
    const ParamLayout& layout, const void* response,
    arena::Var* score, arena::Var* weights) {
    const double at = eta[0].val();
    double s, h;
    builtin_family_eta_weights(i, &at, logit_zi.val(), logit_oi.val(), {},
        data, layout, response, &s, &h);
    score[0] = s - h * (eta[0] - at);
    weights[0] = arena::Var(h);
}

// Unweighted base log-density at an arbitrary response value, templated over
// the AD type. Split out from builtin_family_ll_ad so the zero-inflation
// mixture can evaluate the same density at both the realized y and at 0
// without a second copy of the family dispatch.
template<typename T>
inline T builtin_family_base_ll_ad(
    double yv, int nt, const BuiltinFamilyResponse* r, const T& eta0
) {
    using namespace tulpa::math;
    const double phi = r->phi;
    const T* eta = &eta0;

    // One switch on the code resolved by prepare(), not up to twelve
    // std::string comparisons -- this runs once per observation per reverse
    // sweep, on a quantity that is fixed for the whole fit.
    switch (r->ad_kind) {
    case AdFamily::POISSON: {
        return log_lik_poisson((int)yv, safe_exp(eta[0]));
    }
    case AdFamily::BINOMIAL: {
        return log_lik_binomial((int)yv, nt, inv_logit(eta[0]));
    }
    case AdFamily::NEG_BINOMIAL_2: {
        return log_lik_negbin_log((int)yv, eta[0], T(std::log(phi)));
    }
    case AdFamily::NEG_BINOMIAL_1: {
        // Log link, variance mu (1 + phi). Shape r = mu / phi moves with the
        // mean, so r carries the eta dependence and the lgammas differentiate
        // through it; the log1p(phi) and log(phi) terms are eta-independent.
        T shape = safe_exp(eta[0]) * T(1.0 / phi);
        return (lgamma_fn(T(yv) + shape) - lgamma_fn(shape)
             - T(std::lgamma(yv + 1.0))
             - (T(yv) + shape) * T(std::log1p(phi))
             + T(yv * std::log(phi)));
    }
    case AdFamily::TRUNCATED_POISSON: {
        // Untruncated density minus the retained mass log(1 - exp(-mu)).
        T mu = safe_exp(eta[0]);
        return log_lik_poisson((int)yv, mu)
             - count_truncation_log_mass<T,CountMath>(eta[0], phi, true);
    }
    case AdFamily::TRUNCATED_NEG_BINOMIAL_2: {
        // Untruncated density minus log(1 - exp(-a)), a = phi log1p(mu/phi).
        return log_lik_negbin_log((int)yv, eta[0], T(std::log(phi)))
             - count_truncation_log_mass<T,CountMath>(eta[0], phi, false);
    }
    case AdFamily::BETA_BINOMIAL: {
        // Logit link, mu = P(success), phi = precision a + b. Exact AD log-lik.
        return log_lik_beta_binomial((int)yv, nt, inv_logit(eta[0]), T(phi));
    }
    case AdFamily::STUDENT_T: {
        // Student-t location-scale (identity link): y ~ eta + phi * t_nu,
        // nu = phi2 (NaN => the robust default kStudentTDf), phi the scale.
        const double nu = std::isnan(r->phi2) ? kStudentTDf : r->phi2;
        T z = (T(yv) - eta[0]) * T(1.0 / phi);
        return (T(std::lgamma((nu + 1.0) / 2.0) - std::lgamma(nu / 2.0)
                         - 0.5 * std::log(nu * M_PI * phi * phi))
             - T(0.5 * (nu + 1.0)) * log1p_fn(z * z * T(1.0 / nu)));
    }
    case AdFamily::GAUSSIAN: {
        // Identity link: y ~ N(eta, phi^2). phi is the residual SD (held fixed).
        T resid = T(yv) - eta[0];
        return (T(-0.5 * std::log(2.0 * M_PI * phi * phi))
             - resid * resid * T(1.0 / (2.0 * phi * phi)));
    }
    case AdFamily::LOGNORMAL: {
        // Identity link on the log scale: log(y) ~ N(eta, phi^2). phi is the
        // log-scale SD. The -log(y) Jacobian is eta-independent (data constant).
        const double ly = std::log(std::max(yv, 1e-300));
        T resid = T(ly) - eta[0];
        return (T(-ly - 0.5 * std::log(2.0 * M_PI * phi * phi))
             - resid * resid * T(1.0 / (2.0 * phi * phi)));
    }
    case AdFamily::GAMMA: {
        // Log link: y ~ Gamma(shape = phi, mean = mu = exp(eta)).
        return tulpa::math::log_lik_gamma(std::max(yv, 1e-300), T(phi), safe_exp(eta[0]));
    }
    case AdFamily::INVERSE_GAUSSIAN: {
        // Log link: y ~ IG with mean mu = exp(eta) and variance phi*mu^3.
        // ll = -0.5 log(2 pi phi y^3) - (y-mu)^2 / (2 phi y mu^2). The response
        // is floored the way gamma and lognormal floor theirs, and the y^3 is
        // taken as 3 log y so a small y underflows the log rather than the
        // cube.
        const double ysafe = std::max(yv, 1e-300);
        T mu = safe_exp(eta[0]);
        T resid = T(yv) - mu;
        const double c = -0.5 * (std::log(2.0 * M_PI * phi)
                                 + 3.0 * std::log(ysafe));
        return (T(c)
             - resid * resid * T(1.0 / (2.0 * phi * ysafe)) / (mu * mu));
    }
    case AdFamily::BETA: {
        // Logit link: y ~ Beta(a, b) with a = mu*phi, b = (1-mu)*phi,
        // mu = inv_logit(eta), phi the precision.
        // The response is floored at both ends, the way gamma and lognormal
        // floor theirs: an untouched log(0) is -Inf, and -Inf times the zero
        // adjoint of a data constant is NaN in the gradient rather than a
        // finite refusal in the value.
        const double ly  = std::log(std::max(yv, 1e-300));
        const double l1y = std::log(std::max(1.0 - yv, 1e-300));
        return log_lik_beta_logit(eta[0], T(phi), yv, ly, l1y);
    }
    case AdFamily::UNRESOLVED:
    default:
        break;
    }
    tulpa::stop("builtin_family_ll_ad: no AD likelihood for family '%s'. "
               "builtin_family_has_ad() gates which families reach here and "
               "prepare() resolves the branch, so either the two have fallen "
               "out of step or prepare() was not called.",
               {r->family.c_str()});
}

// LikelihoodFn<T>: per-obs log-likelihood for a built-in family, templated over
// the AD type so the generic log-posterior differentiates straight through it.
//
// When the model carries zero inflation the sampler paths supply the ZI linear
// predictor through the `logit_zi` argument (built from data.X_zi_flat and the
// beta_zi block), and the base density is wrapped in the structural-zero
// mixture. The gradient flows through both predictors because the mixture is
// built from the same templated primitives as the density.
template<typename T>
inline T builtin_family_ll_ad(
    int i, const T* eta, const T& logit_zi, const T& /*logit_oi*/,
    const std::vector<T>& /*params*/, const ModelData& data,
    const ParamLayout& /*layout*/, const void* model_data
) {
    const auto* r   = static_cast<const BuiltinFamilyResponse*>(model_data);
    if (builtin_row_missing(r, i)) return T(0.0);
    const double yv = r->y[i];
    const int    nt = r->n_trials ? r->n_trials[i] : 1;
    // Per-obs likelihood weight, matching builtin_family_ll_double / the score /
    // Fisher Hessian so the potential and its gradient stay consistent under a
    // weighted likelihood. A no-op when weights are absent.
    const double w = r->weights ? r->weights[i] : 1.0;

    if (data.zi_type == ZIType::NONE) {
        if (!r->beta_y.empty() && r->family == "beta") {
            T ll(0);
            for (const auto& y : r->beta_y[i])
                ll = ll + builtin_family_base_ll_ad<T>(y.y, 1, r, eta[0]);
            return T(w)*ll;
        }
        return T(w) * builtin_family_base_ll_ad<T>(yv, nt, r, eta[0]);
    }
    // A zero-truncated base is the hurdle case, where the y = 0 branch is
    // log(pi) alone; mixture_ll takes that limit from the flag rather than
    // through a density at 0 the truncated family does not define.
    const bool trunc = is_zero_truncated(r->family);
    if (trunc && yv == 0.0) {
        return T(w) * zi::mixture_ll(yv, logit_zi, T(0.0), T(0.0), true);
    }
    return T(w) * zi::mixture_ll(
        yv, logit_zi,
        builtin_family_base_ll_ad<T>(yv, nt, r, eta[0]),
        trunc ? T(0.0) : builtin_family_base_ll_ad<T>(0.0, nt, r, eta[0]),
        trunc);
}

} // namespace tulpa

#endif // TULPA_BUILTIN_FAMILY_LL_AD_H
