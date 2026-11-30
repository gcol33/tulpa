// laplace_family_link.h
// Family/link dispatch and per-observation likelihood utilities.
//
// `phi` throughout this header is the family's dispersion read in the SD
// convention: the residual SD for gaussian and lognormal, and the family's own
// shape / size / precision / scale elsewhere. glmm_oracle.h reads the same slot
// in the VARIANCE convention, so the two disagree wherever .phi_is_variance()
// is true (gaussian, lognormal); R converts at each boundary with
// .phi_to_kernel() and .phi_to_registry().

#ifndef TULPA_LAPLACE_FAMILY_LINK_H
#define TULPA_LAPLACE_FAMILY_LINK_H

#include "laplace_likelihoods.h"
#include "tulpa_stop.h"
#include "linalg_fast.h"
#include "omp_threads.h"          // tulpa_parallel_sum (serial route at one thread)
#include "tulpa/portable_math.h"   // thread-safe digamma / trigamma
#include "tulpa/family_density.h"  // mu clamp and per-family log densities
#include <Rcpp.h>
#include <algorithm>
#include <cmath>
#include <limits>
#include <string>
#include <vector>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

namespace tulpa {

// Default degrees of freedom for the Student-t (robust) family, used when no
// phi2 is supplied through the second dispersion channel; nu = 4 is the common
// heavy-tailed drop-in for Gaussian.
constexpr double kStudentTDf = 4.0;

// P(Y > 0) held off zero. Every ratio in TruncationTerm divides by it, and a
// zero-truncated family reaches p = 0 in the limit of a vanishing mean.
constexpr double kProbFloor = 1e-300;

// mu floor on the tweedie log link, which reads mu^(p-1) in a denominator and
// mu^(2-p) in the weight; at mu = 0 one of the two diverges for every p in
// (1, 2).
constexpr double kTweedieMuFloor = 1e-10;

// Width in log space of the tweedie event-count series: summation stops once a
// term falls this many nats below the running peak, where it can no longer move
// the log-sum-exp at double precision.
constexpr double kTweedieSeriesNats = 37.0;

// Hard cap on the tweedie event-count series' term count, belt-and-suspenders
// against the loop below: the finiteness guards on lam/b/la/lb already stop a
// non-finite mu from reaching the series at all, so a well-posed input never
// approaches this many terms.
constexpr int kTweedieSeriesMaxTerms = 100000;

// Curvature floor on the censored / truncated gaussian arms. Both cores are
// log-concave in eta, so a non-positive reading is roundoff at a flat tail; the
// floor is what keeps the Newton Hessian PD there.
constexpr double kCensoredCurvFloor = 1e-12;

// The Student-t degrees of freedom in force: phi2 where the second dispersion
// channel carries one, kStudentTDf where it does not.
inline double student_t_df(double phi2) {
    return std::isnan(phi2) ? kStudentTDf : phi2;
}

// The tweedie variance power. Required: mu^p has no sensible default, so a
// missing phi2 is an error rather than a substitution.
inline double tweedie_power(double phi2) {
    if (std::isnan(phi2)) {
        tulpa::stop("family 'tweedie' needs phi2 (the variance power p).");
    }
    return phi2;
}

// The tweedie power together with the floored mean at eta, which is what every
// branch reading the log link needs.
struct TweedieParams {
    double p;
    double mu;
};

inline TweedieParams tweedie_params(double phi2, double eta) {
    return {tweedie_power(phi2), std::max(std::exp(eta), kTweedieMuFloor)};
}

struct FamilyLink {
    std::string family;
    std::string link;
};

// Every link the mu-space route carries, with whether it is fitted on the open
// half-line eta > 0:
//
//   inverse   mu = 1/eta          singular at eta = 0
//   1mu2      mu = 1/sqrt(eta)    singular at eta = 0
//   sqrt      mu = eta^2          finite at eta = 0, but folds the two branches
//                                 of the parabola onto the same mean: eta and
//                                 -eta are observationally identical, so the
//                                 mode comes in mirror pairs and mu_eta(0) = 0
//                                 makes the Hessian singular between them.
//
// All three are fitted on eta > 0 -- for the first two because mu is undefined
// otherwise, for sqrt because that is the branch that is identified. This is the
// branch glm()'s starting values put you on for each of them.
struct LinkRow {
    const char* name;
    bool positive_eta_domain;
};

inline constexpr LinkRow kLinkRows[] = {
    {"identity", false}, {"log", false},     {"inverse", true},
    {"logit", false},    {"probit", false},  {"cauchit", false},
    {"cloglog", false},  {"sqrt", true},     {"1mu2", true},
};

inline const LinkRow* link_row(const std::string& link) {
    for (const LinkRow& r : kLinkRows) {
        if (link == r.name) return &r;
    }
    return nullptr;
}

inline bool link_has_positive_eta_domain(const std::string& link) {
    const LinkRow* r = link_row(link);
    return r != nullptr && r->positive_eta_domain;
}

// Which branch of the per-observation family ladder a family code selects.
// GENERIC is the mu-space route that reads FamilyResolved::fl.
enum class FamilyKind : int {
    BINOMIAL, POISSON, NEG_BINOMIAL_2, NEG_BINOMIAL_1,
    TRUNCATED_POISSON, TRUNCATED_NEG_BINOMIAL_2, BETA_BINOMIAL,
    STUDENT_T, TWEEDIE, GENERIC
};

// Which branch of the AD likelihood ladder (builtin_family_ll_ad.h) a family
// code selects. That ladder runs once per observation per reverse-mode sweep,
// so comparing the code against up to twelve std::strings there is per-obs work
// on a quantity fixed for the whole fit. This is the same classification
// FamilyKind performs for the double path, over the AD ladder's own branches.
enum class AdFamily : int {
    UNRESOLVED,
    GAUSSIAN, POISSON, BINOMIAL, NEG_BINOMIAL_2, NEG_BINOMIAL_1,
    TRUNCATED_POISSON, TRUNCATED_NEG_BINOMIAL_2, BETA_BINOMIAL, STUDENT_T,
    GAMMA, INVERSE_GAUSSIAN, LOGNORMAL, BETA
};

// Properties a family code carries, one bit each in FamilyRow::props.
//
//   kFamObservedCurvature  obs_grad_hess_for_family has an explicit branch for
//                          the code returning the exact observed curvature
//                          (the generic mu-space route is exact separately,
//                          through generic_mu_route_exact).
//   kFamWorkingIsObserved  the explicit branch's Newton working weight already
//                          is the observed curvature.
//   kFamDiscreteMass       a discrete count distribution, so the density at
//                          y = 0 is a log probability.
//   kFamZeroTruncated      P(Y = 0) is exactly zero.
//   kFamReadsBounds        the density reads a per-observation bound rather
//                          than the point response.
constexpr unsigned kFamObservedCurvature = 1u << 0;
constexpr unsigned kFamWorkingIsObserved = 1u << 1;
constexpr unsigned kFamDiscreteMass      = 1u << 2;
constexpr unsigned kFamZeroTruncated     = 1u << 3;
constexpr unsigned kFamReadsBounds       = 1u << 4;

// One row per compiled family code: the branch each likelihood ladder selects,
// the default link of a family the mu-space ladders carry (null for a family
// they do not), and the property bits above. Adding a family is adding a row.
struct FamilyRow {
    const char* code;
    FamilyKind kind;
    AdFamily ad;
    const char* mu_space_default_link;
    unsigned props;
};

inline constexpr FamilyRow kFamilyRows[] = {
    {"poisson", FamilyKind::POISSON, AdFamily::POISSON, "log",
     kFamObservedCurvature | kFamWorkingIsObserved | kFamDiscreteMass},
    {"binomial", FamilyKind::BINOMIAL, AdFamily::BINOMIAL, "logit",
     kFamObservedCurvature | kFamWorkingIsObserved | kFamDiscreteMass},
    {"neg_binomial_2", FamilyKind::NEG_BINOMIAL_2, AdFamily::NEG_BINOMIAL_2, "log",
     kFamObservedCurvature | kFamWorkingIsObserved | kFamDiscreteMass},
    {"neg_binomial_1", FamilyKind::NEG_BINOMIAL_1, AdFamily::NEG_BINOMIAL_1, nullptr,
     kFamObservedCurvature | kFamDiscreteMass},
    {"beta_binomial", FamilyKind::BETA_BINOMIAL, AdFamily::BETA_BINOMIAL, nullptr,
     kFamObservedCurvature | kFamDiscreteMass},
    {"truncated_poisson", FamilyKind::TRUNCATED_POISSON,
     AdFamily::TRUNCATED_POISSON, nullptr,
     kFamObservedCurvature | kFamWorkingIsObserved | kFamDiscreteMass |
         kFamZeroTruncated},
    {"truncated_neg_binomial_2", FamilyKind::TRUNCATED_NEG_BINOMIAL_2,
     AdFamily::TRUNCATED_NEG_BINOMIAL_2, nullptr,
     kFamObservedCurvature | kFamDiscreteMass | kFamZeroTruncated},
    {"t", FamilyKind::STUDENT_T, AdFamily::STUDENT_T, nullptr,
     kFamObservedCurvature},
    {"tweedie", FamilyKind::TWEEDIE, AdFamily::UNRESOLVED, nullptr,
     kFamObservedCurvature},
    {"gaussian", FamilyKind::GENERIC, AdFamily::GAUSSIAN, "identity", 0u},
    {"lognormal", FamilyKind::GENERIC, AdFamily::LOGNORMAL, "identity", 0u},
    {"gamma", FamilyKind::GENERIC, AdFamily::GAMMA, "log", 0u},
    {"inverse_gaussian", FamilyKind::GENERIC, AdFamily::INVERSE_GAUSSIAN, "log", 0u},
    {"beta", FamilyKind::GENERIC, AdFamily::BETA, "logit", 0u},
    {"interval_gaussian", FamilyKind::GENERIC, AdFamily::UNRESOLVED, nullptr,
     kFamReadsBounds},
    {"truncated_gaussian", FamilyKind::GENERIC, AdFamily::UNRESOLVED, nullptr,
     kFamReadsBounds},
};

// The row whose code is exactly `code`, or null. Allocation-free.
inline const FamilyRow* family_row(const std::string& code) {
    for (const FamilyRow& r : kFamilyRows) {
        if (code == r.code) return &r;
    }
    return nullptr;
}

// Whether the code's row carries any of the property bits in `prop`.
inline bool family_has(const std::string& code, unsigned prop) {
    const FamilyRow* r = family_row(code);
    return r != nullptr && (r->props & prop) != 0u;
}

// A code is either a mu-space family's bare name (its default link) or that
// name, an underscore and a link from kLinkRows. Anything else is read as a
// family of its own on the log link.
inline FamilyLink parse_family_link(const std::string& code) {
    FamilyLink fl;
    for (const FamilyRow& r : kFamilyRows) {
        if (!r.mu_space_default_link) continue;
        if (code == r.code) {
            fl.family = r.code;
            fl.link = r.mu_space_default_link;
            return fl;
        }
        const std::size_t len = std::char_traits<char>::length(r.code);
        if (code.size() > len + 1 && code.compare(0, len, r.code) == 0 &&
            code[len] == '_') {
            const std::string suffix = code.substr(len + 1);
            if (link_row(suffix)) {
                fl.family = r.code;
                fl.link = suffix;
                return fl;
            }
        }
    }
    fl.family = code;
    fl.link = "log";
    return fl;
}

// A family code resolved once, so the per-observation entry points below carry
// no string work at all. The ladders they replace compared
// the code against every special family in turn and then called
// parse_family_link, which builds two std::strings and a concatenated prefix
// per call -- per observation, per objective evaluation. Both entry points take
// this struct; the std::string overloads resolve it and forward, so the ladder
// itself is written once.
struct FamilyResolved {
    FamilyKind kind = FamilyKind::GENERIC;
    FamilyLink fl;              // the mu-space route's family and link
    std::string code;           // the family code as supplied
    bool positive_eta_domain = false;   // link_has_positive_eta_domain(fl.link)
};

// Which branch of the ladders below a family code selects. Allocation-free, so
// a caller that classifies once and then evaluates per observation pays one
// table scan, and a caller that still passes a string pays it per call.
inline FamilyKind family_kind(const std::string& code) {
    const FamilyRow* r = family_row(code);
    return r ? r->kind : FamilyKind::GENERIC;
}

// The AD-ladder branch a family code selects; UNRESOLVED for a code the AD
// ladder does not carry.
inline AdFamily ad_family_kind(const std::string& code) {
    const FamilyRow* r = family_row(code);
    return r ? r->ad : AdFamily::UNRESOLVED;
}

inline FamilyResolved resolve_family(const std::string& code) {
    FamilyResolved r;
    r.kind = family_kind(code);
    r.fl = parse_family_link(code);
    r.code = code;
    r.positive_eta_domain = link_has_positive_eta_domain(r.fl.link);
    return r;
}

// Count-data normalizers are independent of eta and dispersion. Prepared
// responses retain them for likelihood evaluations and worker device payloads.
inline double log_lik_const_for_kind(double y, int n_trials, FamilyKind kind) {
    switch (kind) {
    case FamilyKind::BINOMIAL:
        return log_lik_binomial_const((int)y, n_trials);
    case FamilyKind::BETA_BINOMIAL:
        return math::portable_lchoose(n_trials,y);
    case FamilyKind::POISSON:
    case FamilyKind::TRUNCATED_POISSON:   // its base density is the Poisson one
        return log_lik_poisson_const((int)y);
    case FamilyKind::NEG_BINOMIAL_2:
    case FamilyKind::NEG_BINOMIAL_1:
    case FamilyKind::TRUNCATED_NEG_BINOMIAL_2:
        return -math::portable_lgamma(y+1);
    default:
        return 0.0;
    }
}

// Whether eta lies in the link's domain.
//
// The data log-likelihood is -Inf outside it (log_lik_for_family below), which
// turns the domain into a barrier the Newton loop cannot step across: the
// penalized objective is -Inf there, the line-search acceptance test rejects it,
// and line_search_backtrack refuses a non-finite objective even at its final
// trial. Every iterate the solver holds is therefore interior, so linkinv /
// mu_eta / mu_eta2 are only ever evaluated at eta > 0.
//
// Feasibility of the FIRST iterate is not automatic -- the default latent start
// is x = 0, hence eta = 0, which is on the boundary for all three of these
// links. make_start_feasible() in laplace_newton_loop.h shifts the process
// intercepts so the solve begins interior.
inline bool link_eta_in_domain(double eta, const std::string& link) {
    return eta > 0.0 || !link_has_positive_eta_domain(link);
}

// Defensive floor for the singular links, NOT a modelling choice. The barrier
// keeps every accepted iterate interior, so this is reached only where the
// engine steps without consulting the objective -- the failed-factorization
// fallback in laplace_newton.h. It is here so that path yields a large finite
// number rather than propagating Inf/NaN into a Cholesky.
//
// The value returned is not meaningful: below the floor mu is CONSTANT in eta
// while mu_eta and mu_eta2 report -1e20 and 2e30, so the value and its reported
// derivatives describe different functions. Optimizing against this region reads
// garbage, which is precisely what the barrier exists to prevent -- do not treat
// the floor as an extension of the link.
inline double safe_pos_eta(double eta) {
    constexpr double kEtaFloor = 1e-10;
    return eta < kEtaFloor ? kEtaFloor : eta;
}

// A link whose mu is bounded has a tail that gets small, and the textbook form
// of every one of them recovers that tail by subtracting two nearly-equal
// quantities. The convention here is that a tail is BUILT, never recovered:
// logit branches on the sign of eta, cloglog uses -expm1, cauchit uses
// atan(x) + atan(1/x) = pi/2. The stable form differs per link -- there is no
// shared expression to factor out -- but the rule does not, and a link added
// without it loses a digit per decade of |eta| where the tail is the answer.
inline double linkinv(double eta, const std::string& link) {
    if (link == "identity") return eta;
    if (link == "log") return tulpa_linalg::safe_exp(eta);
    if (link == "inverse") return 1.0 / safe_pos_eta(eta);
    if (link == "logit") return inv_logit_link(eta);
    if (link == "probit") return tulpa::math::portable_pnorm(eta);
    // atan(x) + atan(1/x) = pi/2 for x > 0, so each tail has a form that
    // builds it directly instead of recovering it from 0.5. The two branches
    // are exactly equal to `0.5 + atan(eta) / pi` in exact arithmetic; what
    // they avoid is the cancellation against 0.5, which costs a digit per
    // decade of |eta| once the tail is the small quantity.
    if (link == "cauchit") {
        if (eta < 0.0) return std::atan(-1.0 / eta) / M_PI;
        if (eta > 0.0) return 1.0 - std::atan(1.0 / eta) / M_PI;
        return 0.5;
    }
    // -expm1(-a) keeps full relative accuracy for every a > 0; 1 - exp(-a)
    // cancels as a -> 0 and rounds to exactly 0 once exp(eta) falls below the
    // double spacing at 1, which is mu = 0, outside the support of every
    // consumer of this link.
    if (link == "cloglog") return -std::expm1(-std::exp(eta));
    if (link == "sqrt") return eta * eta;
    if (link == "1mu2") return 1.0 / std::sqrt(safe_pos_eta(eta));
    return tulpa_linalg::safe_exp(eta);
}

// d^K mu / d eta^K for K = 1..4, one link dispatch over every order. mu_eta()
// is the first derivative; the higher orders serve the generic mu-space routes
// of curvature_deta_for_family() / curvature_deta2_for_family() and the observed
// curvature's eta-derivatives, whose K-th eta-derivative of the log density
// reads d^K mu / d eta^K.
template <int K>
inline double mu_eta_deriv(double eta, const std::string& link) {
    static_assert(K >= 1 && K <= 4, "mu_eta_deriv<K>: K must be 1..4");
    if (link == "identity") return K == 1 ? 1.0 : 0.0;
    if (link == "log") return tulpa_linalg::safe_exp(eta);
    if (link == "inverse") {
        double e = safe_pos_eta(eta);
        if constexpr (K == 1) return -1.0 / (e * e);
        else if constexpr (K == 2) return 2.0 / (e * e * e);
        else if constexpr (K == 3) return -6.0 / (e * e * e * e);
        else return 24.0 / (e * e * e * e * e);
    }
    if (link == "logit") {
        double p;
        if (eta > 0) { double e = std::exp(-eta); p = 1.0 / (1.0 + e); }
        else         { double e = std::exp(eta);  p = e / (1.0 + e); }
        if constexpr (K == 1) return p * (1.0 - p);
        else if constexpr (K == 2) return p * (1.0 - p) * (1.0 - 2.0 * p);
        else if constexpr (K == 3) return (1.0 - 6.0 * p + 6.0 * p * p) * p * (1.0 - p);
        else return (1.0 - 2.0 * p) * (1.0 - 12.0 * p + 12.0 * p * p) * p * (1.0 - p);
    }
    if (link == "probit") {
        if constexpr (K == 1) return tulpa::math::portable_dnorm(eta);
        else if constexpr (K == 2) return -eta * tulpa::math::portable_dnorm(eta);
        else if constexpr (K == 3) return (eta * eta - 1.0) * tulpa::math::portable_dnorm(eta);
        else return eta * (3.0 - eta * eta) * tulpa::math::portable_dnorm(eta);
    }
    if (link == "cauchit") {
        const double d = 1.0 + eta * eta;
        if constexpr (K == 1) return 1.0 / (M_PI * d);
        else if constexpr (K == 2) return -2.0 * eta / (M_PI * d * d);
        else if constexpr (K == 3) return 2.0 * (3.0 * eta * eta - 1.0) / (M_PI * d * d * d);
        else return 24.0 * eta * (1.0 - eta * eta) / (M_PI * d * d * d * d);
    }
    if (link == "cloglog") {
        const double ee = std::exp(eta);
        if constexpr (K == 1) return std::exp(eta - ee);
        else if constexpr (K == 2) return std::exp(eta - ee) * (-std::expm1(eta));
        else if constexpr (K == 3) return std::exp(eta - ee) * (1.0 - 3.0 * ee + ee * ee);
        else return std::exp(eta - ee) * (1.0 - 7.0 * ee + 6.0 * ee * ee - ee * ee * ee);
    }
    if (link == "sqrt") {
        if constexpr (K == 1) return 2.0 * eta;
        else if constexpr (K == 2) return 2.0;
        else return 0.0;
    }
    if (link == "1mu2") {
        double e = safe_pos_eta(eta);
        if constexpr (K == 1) return -0.5 / (e * std::sqrt(e));
        else if constexpr (K == 2) return 0.75 / (e * e * std::sqrt(e));
        else if constexpr (K == 3) return -1.875 / (e * e * e * std::sqrt(e));
        else return 6.5625 / (e * e * e * e * std::sqrt(e));
    }
    return tulpa_linalg::safe_exp(eta);
}

inline double mu_eta(double eta, const std::string& link)  { return mu_eta_deriv<1>(eta, link); }
inline double mu_eta2(double eta, const std::string& link) { return mu_eta_deriv<2>(eta, link); }
inline double mu_eta3(double eta, const std::string& link) { return mu_eta_deriv<3>(eta, link); }
inline double mu_eta4(double eta, const std::string& link) { return mu_eta_deriv<4>(eta, link); }

// A family name that reaches the mu-space dispatch below without matching a
// branch is a programming error, not a data condition: every fitting path is
// gated by the R registry, so an unmatched name means a family was registered
// in R without a compiled counterpart. These three functions used to end in
// the Poisson branch, which made that mistake silent -- the model fitted, and
// fitted the wrong likelihood. Failing here turns it into a build-time-visible
// error the first time the family is exercised.
[[noreturn]] inline void unknown_family_stop(const char* fn,
                                             const std::string& family) {
    tulpa::stop("%s: no compiled implementation for family '%s'. Families "
               "defined in the R registry must be added to "
               "laplace_family_link.h before they can be fitted.",
               {fn, family.c_str()});
}

// The families the mu-space ladders below implement. Every one of variance_fn,
// grad_mu, dgrad_mu_dmu, d2grad_mu_dmu2 and log_lik_mu carries exactly these
// branches and calls unknown_family_stop on anything else, so the list lives
// here rather than being restated by each caller that has to ask in advance.
inline bool mu_space_family_supported(const std::string& base) {
    const FamilyRow* r = family_row(base);
    return r != nullptr && r->mu_space_default_link != nullptr;
}

// The WORKING variance: the V for which dmu^2 / V is the Fisher information per
// observation on eta. This is not Var(y) wherever the two differ -- see the
// binomial and beta arms below -- and nothing consumes it as a response
// variance; its only callers are the dmu^2 / V composition in
// grad_hess_for_family and the quotient rule in curvature_deta_for_family,
// neither of which a family under mu_route_weight_is_observed reaches: its
// Newton weight is the observed curvature, and the beta arm here is the
// expected information it is weighed against.
inline double variance_fn(double mu, double phi, const std::string& family, int n_trials) {
    if (family == "gaussian") return phi * phi;
    if (family == "lognormal") return phi * phi;
    // y ~ Bin(n, mu) has Var(y) = n mu (1-mu), but the Fisher information on eta
    // is n (dmu/deta)^2 / (mu (1-mu)), so the V that dmu^2 / V must divide by is
    // mu (1-mu) / n -- the proportion-scale variance function, as in glm's
    // binomial()$variance on a proportion response. Returning the RESPONSE
    // variance here made the working weight a factor of n^2 too small for every
    // non-canonical binomial link (probit, cloglog, cauchit, log) at n > 1. The
    // canonical logit link never reached this: grad_hess_for_family answers
    // binomial from neg_hess_log_lik_binomial before the generic route, which is
    // why only the suffixed forms were affected, and n = 1 hid it there.
    if (family == "binomial") return mu * (1.0 - mu) / n_trials;
    if (family == "poisson") return mu;
    if (family == "neg_binomial_2") return mu + mu * mu / phi;
    if (family == "gamma") return mu * mu / phi;
    if (family == "inverse_gaussian") return phi * mu * mu * mu;
    if (family == "beta") {
        // V s.t. dmu^2 / V = Fisher info per obs on eta,
        // phi^2 * (trigamma(mu*phi) + trigamma((1-mu)*phi)) * dmu^2
        // (Ferrari & Cribari-Neto 2004). The expected form; the Newton weight
        // is the observed one, which adds the score term -(1 - 2 mu) dmu g_mu.
        double tg = tulpa::math::portable_trigamma(mu * phi) + tulpa::math::portable_trigamma((1.0 - mu) * phi);
        return 1.0 / (phi * phi * tg);
    }
    unknown_family_stop("variance_fn", family);
}

inline double grad_mu(double y, double mu, double phi, const std::string& family, int n_trials) {
    if (family == "gaussian") return grad_log_lik_gaussian(y, mu, phi);
    if (family == "lognormal") {
        // eta = E[log Y]; gradient wrt eta equals gradient wrt mu under
        // identity link. log p(y|eta) = -log(y) - 0.5*log(2pi phi^2)
        //                              - (log(y) - eta)^2 / (2 phi^2)
        // d/d eta = (log(y) - eta) / phi^2.
        double ly = std::log(std::max(y, 1e-300));
        return grad_log_lik_gaussian(ly, mu, phi);
    }
    if (family == "binomial") return ((int)y - n_trials * mu) / (mu * (1.0 - mu));
    if (family == "poisson") return (int)y / mu - 1.0;
    if (family == "neg_binomial_2") return (int)y / mu - ((int)y + phi) / (mu + phi);
    if (family == "gamma") return phi * (y - mu) / (mu * mu);
    if (family == "inverse_gaussian") return (y - mu) / (phi * mu * mu * mu);
    if (family == "beta") {
        // d log f / d mu = phi * (y* - mu*) with y* = logit(y),
        // mu* = digamma(mu*phi) - digamma((1-mu)*phi).
        return math::beta_mu_score(y, mu, phi);
    }
    unknown_family_stop("grad_mu", family);
}

// d grad_mu / d mu and its next derivative: the mu-space curvature ladder that
// turns the score above into the OBSERVED curvature of the same log density.
//
// With l(eta) = L(mu(eta)), L' = grad_mu and u = mu_eta,
//
//     -l''  = -(L'' u^2 + L' u1)
//     -l''' = -(L''' u^3 + 3 L'' u u1 + L' u2)
//
// so these two are all the generic mu-space route needs on top of what it
// already carries. They differentiate grad_mu ITSELF, not the expected weight
// dmu^2 / V -- for a family whose score is the exponential-dispersion form the
// two ladders meet in expectation, and for beta they do not meet at all, which
// is why beta's Newton weight is built from this ladder
// (mu_route_weight_is_observed).
inline double dgrad_mu_dmu(double y, double mu, double phi,
                           const std::string& family, int n_trials) {
    if (family == "gaussian" || family == "lognormal") {
        return -neg_hess_log_lik_gaussian(y, mu, phi);
    }
    if (family == "binomial") {
        const double P = mu * (1.0 - mu), Pp = 1.0 - 2.0 * mu;
        const double r = (double)(int)y - (double)n_trials * mu;
        return -(double)n_trials / P - r * Pp / (P * P);
    }
    if (family == "poisson") return -(double)(int)y / (mu * mu);
    if (family == "neg_binomial_2") {
        const double yi = (double)(int)y;
        return -yi / (mu * mu) + (yi + phi) / ((mu + phi) * (mu + phi));
    }
    if (family == "gamma") return -phi * (2.0 * y - mu) / (mu * mu * mu);
    if (family == "inverse_gaussian") {
        const double m2 = mu * mu;
        return -(3.0 * y - 2.0 * mu) / (phi * m2 * m2);
    }
    if (family == "beta") {
        return -phi * phi * (tulpa::math::portable_trigamma(mu * phi)
                             + tulpa::math::portable_trigamma((1.0 - mu) * phi));
    }
    unknown_family_stop("dgrad_mu_dmu", family);
}

inline double d2grad_mu_dmu2(double y, double mu, double phi,
                             const std::string& family, int n_trials) {
    if (family == "gaussian" || family == "lognormal") return 0.0;
    if (family == "binomial") {
        // P = mu(1-mu), P' = 1-2mu, P'' = -2; g = (y - n mu) / P.
        const double P = mu * (1.0 - mu), Pp = 1.0 - 2.0 * mu;
        const double r = (double)(int)y - (double)n_trials * mu;
        return 2.0 * (double)n_trials * Pp / (P * P)
             - r * (-2.0 * P - 2.0 * Pp * Pp) / (P * P * P);
    }
    if (family == "poisson") return 2.0 * (double)(int)y / (mu * mu * mu);
    if (family == "neg_binomial_2") {
        const double yi = (double)(int)y, s = mu + phi;
        return 2.0 * yi / (mu * mu * mu) - 2.0 * (yi + phi) / (s * s * s);
    }
    if (family == "gamma") {
        const double m2 = mu * mu;
        return phi * (6.0 * y - 2.0 * mu) / (m2 * m2);
    }
    if (family == "inverse_gaussian") {
        const double m2 = mu * mu;
        return (12.0 * y - 6.0 * mu) / (phi * m2 * m2 * mu);
    }
    if (family == "beta") {
        const double p3 = phi * phi * phi;
        return -p3 * (tulpa::math::portable_tetragamma(mu * phi)
                      - tulpa::math::portable_tetragamma((1.0 - mu) * phi));
    }
    unknown_family_stop("d2grad_mu_dmu2", family);
}

// d3 grad_mu / d mu3, the next rung: with it the ladder reaches the fourth
// eta-derivative of the log density, -l'''' = -(L'''' u^4 + 6 L''' u^2 u1
// + L'' (3 u1^2 + 4 u u2) + L' u3), which is the second eta-derivative of an
// observed Newton weight on the mu-space route.
inline double d3grad_mu_dmu3(double y, double mu, double phi,
                             const std::string& family, int n_trials) {
    if (family == "gaussian" || family == "lognormal") return 0.0;
    if (family == "binomial") {
        // g = r / P with r = y - n mu, P = mu(1-mu), P' = 1-2mu, P'' = -2.
        const double P = mu * (1.0 - mu), Pp = 1.0 - 2.0 * mu;
        const double r = (double)(int)y - (double)n_trials * mu;
        const double n = (double)n_trials, P2 = P * P, P3 = P2 * P;
        return -6.0 * n / P2 - 6.0 * n * Pp * Pp / P3
               - 12.0 * r * Pp / P3 - 6.0 * r * Pp * Pp * Pp / (P3 * P);
    }
    if (family == "poisson") {
        const double m2 = mu * mu;
        return -6.0 * (double)(int)y / (m2 * m2);
    }
    if (family == "neg_binomial_2") {
        const double yi = (double)(int)y, s = mu + phi;
        const double m2 = mu * mu, s2 = s * s;
        return -6.0 * yi / (m2 * m2) + 6.0 * (yi + phi) / (s2 * s2);
    }
    if (family == "gamma") {
        const double m2 = mu * mu;
        return phi * (6.0 * mu - 24.0 * y) / (m2 * m2 * mu);
    }
    if (family == "inverse_gaussian") {
        const double m2 = mu * mu;
        return (24.0 * mu - 60.0 * y) / (phi * m2 * m2 * m2);
    }
    if (family == "beta") {
        const double p2 = phi * phi;
        return -p2 * p2 * (tulpa::math::portable_pentagamma(mu * phi)
                           + tulpa::math::portable_pentagamma((1.0 - mu) * phi));
    }
    unknown_family_stop("d3grad_mu_dmu3", family);
}

// Whether a family on the generic mu-space route takes the OBSERVED curvature
// -l'' as its Newton weight rather than the expected one dmu^2 / V.
//
// The two differ by the score term -(L' u1): for the beta density that term is
// -(1 - 2 mu) dmu g_mu under the logit link, and it is not small relative to
// the expected information wherever the response sits away from its mean.
// Newton on the expected weight is then a fixed-point iteration whose
// contraction is the ratio of the two curvatures -- measured at 0.80 per step
// on a beta cover arm, 61 steps to a 1e-6 residual -- where Newton on the
// observed one converges quadratically. The observed weight can be negative
// at a single observation; every Newton loop a beta arm reaches factorizes
// the assembled Hessian under a positive-definiteness guard (the LM ridge or
// the eigen clamp), so the sign of one term is not a step the loop takes.
inline bool mu_route_weight_is_observed(const std::string& base) {
    return base == "beta";
}

// The observed score and curvature of l(eta) = L(mu(eta)) from the ladder
// values: L' = g, L'' = gp, u = mu_eta, u1 = mu_eta2. Every reader of the
// observed form on the mu-space route -- the Newton weight where it is the
// observed one, the grouped beta row, the mode-Jacobian curvature -- composes
// it here, so there is one expression of -l'' = -(L'' u^2 + L' u1).
inline double obs_neg_hess_mu_route(double g, double gp, double u, double u1) {
    return -(gp * u * u + g * u1);
}

// -l''' = -(L''' u^3 + 3 L'' u u1 + L' u2): the eta-derivative of the observed
// curvature above, with gpp = L''' and u2 = mu_eta3.
inline double obs_curvature_deta_mu_route(double g, double gp, double gpp,
                                          double u, double u1, double u2) {
    return -(gpp * u * u * u + 3.0 * gp * u * u1 + g * u2);
}

// -l'''' = -(L'''' u^4 + 6 L''' u^2 u1 + L'' (3 u1^2 + 4 u u2) + L' u3), the
// next eta-derivative, with gppp = L'''' and u3 = mu_eta4.
inline double obs_curvature_deta2_mu_route(double g, double gp, double gpp,
                                           double gppp, double u, double u1,
                                           double u2, double u3) {
    return -(gppp * u * u * u * u + 6.0 * gpp * u * u * u1
             + gp * (3.0 * u1 * u1 + 4.0 * u * u2) + g * u3);
}

inline double log_lik_mu(double y, double mu, double phi, const std::string& family, int n_trials) {
    if (family == "gaussian") return log_lik_gaussian(y, mu, phi);
    if (family == "lognormal") return log_lik_lognormal(y, mu, phi);
    if (family == "binomial") {
        double p = clamp_mu_unit(mu);
        // lchoose keeps this a true log-density, matching the poisson arm below
        // (which keeps its lgamma(y+1)), dbinom(), and the other kernels.
        return (int)y * std::log(p) + (n_trials - (int)y) * std::log(1.0 - p)
               + tulpa::math::portable_lchoose((double) n_trials, y);
    }
    if (family == "poisson") {
        double safe_mu = std::max(mu, kMuFloor);
        return (int)y * std::log(safe_mu) - safe_mu - tulpa::math::portable_lgamma((int)y + 1.0);
    }
    if (family == "neg_binomial_2") {
        double safe_mu = std::max(mu, kMuFloor);
        return log_lik_negbin((int)y, std::log(safe_mu), phi);
    }
    if (family == "gamma") {
        return log_lik_gamma(y, mu, phi);
    }
    if (family == "inverse_gaussian") {
        double r = y - mu;
        return -0.5 * std::log(2.0 * M_PI * phi * y * y * y)
               - r * r / (2.0 * phi * mu * mu * y);
    }
    if (family == "beta") return log_lik_beta(y, mu, phi);
    unknown_family_stop("log_lik_mu", family);
}

// Tweedie compound Poisson-gamma log-density (1 < p < 2), log link upstream:
// mean mu, dispersion phi, power p. Exact zero mass exp(-lambda); positive y
// via the event-count series (Dunn & Smyth 2005), log-sum-exp'd from the
// dominating index j_max = y^(2-p) / (phi (2-p)) until terms fall 37 nats
// below the running peak. Mirrors .tweedie_loglik in R/family_loglik.R.
inline double log_lik_tweedie(double y, double mu, double phi, double p) {
    mu = std::max(mu, kTweedieMuFloor);
    // A NaN mu (a NaN eta upstream) survives std::max unchanged, and an
    // overflowed mu (exp(eta) at an extreme proposal) makes lam/b below
    // infinite -- either way the density at this point is unreachable, so
    // decline before the series rather than let Inf - Inf turn every term
    // NaN and the loop below run forever (gcol33/tulpa#789).
    if (!std::isfinite(mu)) return R_NegInf;
    const double lam = std::pow(mu, 2.0 - p) / (phi * (2.0 - p));
    if (y < 0.0) return R_NegInf;
    if (y <= 0.0) return std::isfinite(lam) ? -lam : R_NegInf;
    const double a  = (2.0 - p) / (p - 1.0);
    const double b  = std::pow(mu, 1.0 - p) / (phi * (p - 1.0));
    if (!std::isfinite(lam) || !(b > 0.0) || !std::isfinite(b)) return R_NegInf;
    const double la = std::log(lam), lb = std::log(b), ly = std::log(y);
    auto logterm = [&](double n) {
        return n * la - tulpa::math::portable_lgamma(n + 1.0) + n * a * lb
             + (n * a - 1.0) * ly - tulpa::math::portable_lgamma(n * a);
    };
    const double jmax = std::pow(y, 2.0 - p) / (phi * (2.0 - p));
    const int n0 = std::max(1, (int)std::lround(jmax));
    std::vector<double> terms;
    double lmax = logterm((double)n0);
    if (!std::isfinite(lmax)) return R_NegInf;
    terms.push_back(lmax);
    for (int n = n0 + 1; n < n0 + kTweedieSeriesMaxTerms; ++n) {
        const double lt = logterm((double)n);
        if (!std::isfinite(lt)) break;
        terms.push_back(lt);
        if (lt > lmax) lmax = lt;
        if (lt < lmax - kTweedieSeriesNats) break;
    }
    for (int n = n0 - 1; n >= 1 && n > n0 - kTweedieSeriesMaxTerms; --n) {
        const double lt = logterm((double)n);
        if (!std::isfinite(lt)) break;
        terms.push_back(lt);
        if (lt > lmax) lmax = lt;
        if (lt < lmax - kTweedieSeriesNats) break;
    }
    double s = 0.0;
    for (double lt : terms) s += std::exp(lt - lmax);
    return lmax + std::log(s) - lam - b * y;
}

// ---------------------------------------------------------------------------
// Zero-truncated count families.
//
// Both shipped truncated families condition an untruncated count law on y >= 1,
// so both subtract the same retained-mass term log P(Y > 0) from the density
// and the same derivatives of it from the score and curvature. Writing
// P(Y > 0) = 1 - exp(-a) makes the two differ only in a and its eta-derivatives:
//
//   truncated_poisson         a = mu,                 da = mu,   d2a = mu,
//                                                     d3a = mu
//   truncated_neg_binomial_2  a = phi log1p(mu/phi),  da = phi mu / (phi + mu),
//                                                     d2a = phi^2 mu / (phi + mu)^2,
//                                                     d3a = phi^2 mu (phi - mu) / (phi + mu)^3
//
// so the pieces below are computed once from (a, da, d2a) and reused by the
// density, the working weight and the observed curvature. That keeps the three
// from drifting apart, which is the failure mode a per-family copy invites.
// Mirrors truncated_poisson / truncated_neg_binomial_2 in R/family_loglik.R.
struct TruncationTerm {
    double q;         // P(Y = 0) = exp(-a)
    double p;         // P(Y > 0) = 1 - exp(-a)
    double p_safe;    // p floored at kProbFloor: the denominator of every ratio
    double dp;        // d P(Y > 0) / d eta
    double d2p;       // d2 P(Y > 0) / d eta2
    double log_p;     // log P(Y > 0)
    double dlog_p;    // d log P(Y > 0) / d eta
    double d2log_p;   // d2 log P(Y > 0) / d eta2
    double e_weight;  // expected curvature contribution of the truncation
};

inline bool is_zero_truncated(const std::string& family) {
    return family_has(family, kFamZeroTruncated);
}

inline TruncationTerm truncation_term(double a, double da, double d2a) {
    TruncationTerm t;
    t.q = std::exp(-a);                         // P(Y = 0)
    t.p = -std::expm1(-a);
    t.p_safe = t.p > kProbFloor ? t.p : kProbFloor;
    const double q = t.q;
    const double psafe = t.p_safe;
    t.log_p = tulpa::math::log1m_exp(a);
    const double dp  = q * da;
    const double d2p = q * (d2a - da * da);
    t.dp  = dp;
    t.d2p = d2p;
    t.dlog_p  = dp / psafe;
    t.d2log_p = (d2p * psafe - dp * dp) / (psafe * psafe);
    // Var(y | y > 0) through the link: positive for every a > 0, so the Newton
    // Hessian stays PD without a Fisher fallback (unlike the observed form,
    // which carries y).
    t.e_weight = da / psafe - q * da * da / (psafe * psafe);
    return t;
}

// d3 log P(Y > 0) / d eta3, the next rung on the same (q, p) the term carries.
// Separate from TruncationTerm because only the observed-curvature ladder needs
// it and it is the one piece that reads the third shape derivative d3a.
inline double truncation_d3log_p(const TruncationTerm& t,
                                 double da, double d2a, double d3a) {
    const double ps  = t.p_safe;
    const double d3p = t.q * (d3a - 3.0 * da * d2a + da * da * da);
    return d3p / ps
         - 3.0 * t.dp * t.d2p / (ps * ps)
         + 2.0 * t.dp * t.dp * t.dp / (ps * ps * ps);
}

// (a, da, d2a) for a truncated family at the current eta, and the third
// eta-derivative d3a when a non-null pointer is passed. `mu` is the untruncated
// mean; phi is the NB size and is ignored by the Poisson arm.
inline void truncation_shape(FamilyKind kind, double mu, double phi,
                             double* a, double* da, double* d2a,
                             double* d3a = nullptr) {
    if (kind == FamilyKind::TRUNCATED_POISSON) {
        *a = mu; *da = mu; *d2a = mu;
        if (d3a) *d3a = mu;
        return;
    }
    const double s = phi + mu;
    *a   = phi * std::log1p(mu / phi);
    *da  = phi * mu / s;
    *d2a = phi * phi * mu / (s * s);
    if (d3a) *d3a = phi * phi * mu * (phi - mu) / (s * s * s);
}

inline void truncation_shape(const std::string& family, double mu, double phi,
                             double* a, double* da, double* d2a,
                             double* d3a = nullptr) {
    truncation_shape(family == "truncated_poisson"
                         ? FamilyKind::TRUNCATED_POISSON
                         : FamilyKind::TRUNCATED_NEG_BINOMIAL_2,
                     mu, phi, a, da, d2a, d3a);
}

struct GradHess {
    double grad;
    double neg_hess;
};

// Score + Newton working weight, with the family already classified. `fl` is
// read only on the GENERIC (mu-space) branch and may be null for every other
// kind; it is what the two public entry points below differ in supplying --
// the resolved one hands over a FamilyLink parsed once per fit, the string one
// parses it here, and the ladder itself is written only here.
inline GradHess grad_hess_for_family_core(
    double y, int n_trials, double eta, FamilyKind kind, const FamilyLink* fl,
    double phi, double phi2
) {
    // One inverse link serves the score and the weight; the arithmetic is
    // that of grad_log_lik_* / neg_hess_log_lik_*, so the values match them
    // bit for bit.
    if (kind == FamilyKind::BINOMIAL) {
        const double p = binomial_mean_logit(eta);
        return {(int)y - n_trials * p, n_trials * p * (1.0 - p)};
    }
    if (kind == FamilyKind::POISSON) {
        const double mu = poisson_mean_log(eta);
        return {(int)y - mu, mu};
    }
    if (kind == FamilyKind::NEG_BINOMIAL_2) {
        return {grad_log_lik_negbin((int)y, eta, phi),
                neg_hess_log_lik_negbin((int)y, eta, phi)};
    }
    if (kind == FamilyKind::NEG_BINOMIAL_1) {
        // Score is exact. The working weight is the quasi-likelihood IRLS
        // weight (dmu/deta)^2 / V(mu) = mu / (1 + phi), the form glmmTMB uses;
        // it is positive everywhere, so Newton needs no Fisher fallback. It is
        // NOT the Fisher information -- because the shape r = mu/phi moves with
        // the mean, the exact expected curvature is r^2 sum_{k>=0} P(y>k)/(r+k)^2,
        // a series with no elementary closed form. The observed curvature is
        // available exactly, through obs_grad_hess_for_family below.
        const double mu = std::max(tulpa_linalg::safe_exp(eta), 1e-15);
        const double r  = mu / phi;
        const double grad = r * (polygamma_rising_difference(0, (int)y, r)
                                 - std::log1p(phi));
        return {grad, mu / (1.0 + phi)};
    }
    if (kind == FamilyKind::TRUNCATED_POISSON ||
        kind == FamilyKind::TRUNCATED_NEG_BINOMIAL_2) {
        const double mu = std::max(tulpa_linalg::safe_exp(eta), 1e-15);
        double a, da, d2a;
        truncation_shape(kind, mu, phi, &a, &da, &d2a);
        const TruncationTerm t = truncation_term(a, da, d2a);
        const double base_grad = (kind == FamilyKind::TRUNCATED_POISSON)
            ? grad_log_lik_poisson((int)y, eta)
            : grad_log_lik_negbin((int)y, eta, phi);
        return {base_grad - t.dlog_p, t.e_weight};
    }
    if (kind == FamilyKind::BETA_BINOMIAL) {
        // Beta-binomial (logit link, mu = P(success), phi = precision a + b).
        // Score is exact; the working weight is the moment-based Fisher weight
        // n mu(1-mu) / D with the overdispersion factor D = 1 + (n-1)/(phi+1)
        // (D -> 1 recovers the binomial weight as phi -> Inf). Always positive.
        double mu = linkinv(eta, "logit");
        mu = clamp_mu_unit(mu);
        double a = mu * phi, b = (1.0 - mu) * phi;
        double dmu = mu * (1.0 - mu);
        double n = (double)n_trials;
        double grad = phi * (polygamma_rising_difference(0, (int)y, a)
                             - polygamma_rising_difference(0, n_trials - (int)y, b)) * dmu;
        double D = 1.0 + (n - 1.0) / (phi + 1.0);
        return {grad, n * mu * (1.0 - mu) / D};
    }
    if (kind == FamilyKind::STUDENT_T) {
        // Student-t location-scale (identity link): y ~ eta + phi * t_nu, with
        // nu = phi2 (NaN => the robust default kStudentTDf) and phi the scale.
        // Score is exact; the working weight is the constant Fisher information
        // (nu+1)/((nu+3) phi^2), which is positive and needs no Fisher fallback
        // (unlike the redescending observed information of the heavy tails).
        const double nu = student_t_df(phi2);
        double resid = y - eta;
        double grad = (nu + 1.0) * resid / (nu * phi * phi + resid * resid);
        return {grad, (nu + 1.0) / ((nu + 3.0) * phi * phi)};
    }
    if (kind == FamilyKind::TWEEDIE) {
        // Compound Poisson-gamma (log link), phi2 = power p in (1, 2). EDM
        // score through the log link, (y - mu)/(phi mu^(p-1)); expected
        // Fisher weight mu^(2-p)/phi. Always positive, no fallback needed.
        const TweedieParams tw = tweedie_params(phi2, eta);
        const double p = tw.p, mu = tw.mu;
        return {(y - mu) / (phi * std::pow(mu, p - 1.0)),
                std::pow(mu, 2.0 - p) / phi};
    }

    double mu = linkinv(eta, fl->link);
    double dmu = mu_eta(eta, fl->link);
    mu = clamp_mu_for_family(mu, fl->family);

    double g = grad_mu(y, mu, phi, fl->family, n_trials);
    if (mu_route_weight_is_observed(fl->family)) {
        const double gp = dgrad_mu_dmu(y, mu, phi, fl->family, n_trials);
        return {g * dmu, obs_neg_hess_mu_route(g, gp, dmu, mu_eta2(eta, fl->link))};
    }
    double V = variance_fn(mu, phi, fl->family, n_trials);
    return {g * dmu, dmu * dmu / V};
}

// The resolved entry: no string work at all, the family having been classified
// and its link parsed once at spec construction.
inline GradHess grad_hess_for_family(
    double y, int n_trials, double eta, const FamilyResolved& fr,
    double phi, double phi2 = std::numeric_limits<double>::quiet_NaN()
) {
    return grad_hess_for_family_core(y, n_trials, eta, fr.kind, &fr.fl,
                                     phi, phi2);
}

inline GradHess grad_hess_for_family(
    double y, int n_trials, double eta,
    const std::string& family, double phi,
    double phi2 = std::numeric_limits<double>::quiet_NaN()
) {
    const FamilyKind kind = family_kind(family);
    if (kind != FamilyKind::GENERIC) {
        return grad_hess_for_family_core(y, n_trials, eta, kind, nullptr,
                                         phi, phi2);
    }
    const FamilyLink fl = parse_family_link(family);
    return grad_hess_for_family_core(y, n_trials, eta, kind, &fl, phi, phi2);
}

// Per-observation log-density, with the family already classified and its
// eta-independent term already evaluated. `ll_const` is the count-data
// normalizer from log_lik_const_for_kind(y, n_trials, kind).
// `fl` and `pos_eta_domain` are read only on the GENERIC
// branch; every other kind may pass a null `fl`.
inline double log_lik_for_family_core(
    double y, int n_trials, double eta, FamilyKind kind, const FamilyLink* fl,
    bool pos_eta_domain, double phi, double phi2, double ll_const
) {
    if (kind == FamilyKind::BINOMIAL) {
        return log_lik_binomial_kernel((int)y, n_trials, eta) + ll_const;
    }
    if (kind == FamilyKind::POISSON) {
        return log_lik_poisson_kernel((int)y, eta) + ll_const;
    }
    if (kind == FamilyKind::NEG_BINOMIAL_2) return log_lik_negbin((int)y, eta, phi,-ll_const);
    if (kind == FamilyKind::NEG_BINOMIAL_1) {
        // Log link, variance mu (1 + phi): in NB(r, p) form the shape moves
        // with the mean, r = mu / phi, and p = 1 / (1 + phi) is constant.
        const double mu = std::max(tulpa_linalg::safe_exp(eta), 1e-15);
        const double r  = mu / phi;
        const double yi = (double)(int)y;
        return log_rising_factorial((int)y, r) + ll_const
             - (yi + r) * std::log1p(phi) + yi * std::log(phi);
    }
    if (kind == FamilyKind::TRUNCATED_POISSON ||
        kind == FamilyKind::TRUNCATED_NEG_BINOMIAL_2) {
        const double yi = (double)(int)y;
        if (yi < 1.0) return R_NegInf;   // support is y >= 1
        const double mu = std::max(tulpa_linalg::safe_exp(eta), 1e-15);
        const double base = (kind == FamilyKind::TRUNCATED_POISSON)
            ? log_lik_poisson_kernel((int)y, eta) + ll_const
            : log_lik_negbin((int)y, eta, phi,-ll_const);
        double a, da, d2a;
        truncation_shape(kind, mu, phi, &a, &da, &d2a);
        return base - truncation_term(a, da, d2a).log_p;
    }
    if (kind == FamilyKind::BETA_BINOMIAL) {
        double mu = linkinv(eta, "logit");
        mu = clamp_mu_unit(mu);
        return math::beta_binomial_log_pmf(static_cast<int>(y),n_trials,mu,1-mu,phi,ll_const);
    }
    if (kind == FamilyKind::STUDENT_T) {
        const double nu = student_t_df(phi2);
        double r = (y - eta) / phi;
        return tulpa::math::portable_lgamma((nu + 1.0) / 2.0) - tulpa::math::portable_lgamma(nu / 2.0)
             - 0.5 * std::log(nu * M_PI * phi * phi)
             - 0.5 * (nu + 1.0) * std::log1p(r * r / nu);
    }
    if (kind == FamilyKind::TWEEDIE) {
        return log_lik_tweedie(y, std::exp(eta), phi, tweedie_power(phi2));
    }

    // Domain barrier for the eta > 0 links. -Inf here is what stops the Newton
    // line search from stepping out of the domain; see link_eta_in_domain.
    if (pos_eta_domain && eta <= 0.0) return R_NegInf;
    double mu = linkinv(eta, fl->link);
    mu = clamp_mu_for_family(mu, fl->family);
    return log_lik_mu(y, mu, phi, fl->family, n_trials);
}

// The log-density and its eta-space score / Fisher weight at one point, for a
// resolved family: what log_lik_for_family_core and grad_hess_for_family_core
// return, bit for bit. Binomial and Poisson read their exp once for all three;
// every other kind composes the two calls.
inline double log_lik_grad_hess_for_family_core(
    double y, int n_trials, double eta, FamilyKind kind, const FamilyLink* fl,
    bool pos_eta_domain, double phi, double phi2, double ll_const,
    GradHess& gh
) {
    if (kind == FamilyKind::BINOMIAL) {
        const double e = binomial_exp_neg_abs(eta);
        const double p = binomial_mean_logit_e(eta, e);
        gh = {(int)y - n_trials * p, n_trials * p * (1.0 - p)};
        return log_lik_binomial_kernel_e((int)y, n_trials, eta, e) + ll_const;
    }
    if (kind == FamilyKind::POISSON) {
        const double mu = poisson_mean_log(eta);
        gh = {(int)y - mu, mu};
        return ((int)y * eta - mu) + ll_const;
    }
    gh = grad_hess_for_family_core(y, n_trials, eta, kind, fl, phi, phi2);
    return log_lik_for_family_core(y, n_trials, eta, kind, fl, pos_eta_domain,
                                   phi, phi2, ll_const);
}

// The resolved entry: no string work, and the caller supplies the constant it
// precomputed once per fit.
inline double log_lik_for_family(
    double y, int n_trials, double eta, const FamilyResolved& fr,
    double phi, double phi2, double ll_const
) {
    return log_lik_for_family_core(y, n_trials, eta, fr.kind, &fr.fl,
                                   fr.positive_eta_domain, phi, phi2, ll_const);
}

inline double log_lik_for_family(
    double y, int n_trials, double eta,
    const std::string& family, double phi,
    double phi2 = std::numeric_limits<double>::quiet_NaN()
) {
    const FamilyKind kind = family_kind(family);
    if (kind != FamilyKind::GENERIC) {
        return log_lik_for_family_core(y, n_trials, eta, kind, nullptr, false,
                                       phi, phi2,
                                       log_lik_const_for_kind(y, n_trials, kind));
    }
    const FamilyLink fl = parse_family_link(family);
    return log_lik_for_family_core(y, n_trials, eta, kind, &fl,
                                   link_has_positive_eta_domain(fl.link),
                                   phi, phi2, 0.0);
}

// Whether a family code reaches the generic mu-space route with BOTH ladders
// covering it -- grad_mu / dgrad_mu_dmu / d2grad_mu_dmu2 for the family and
// mu_eta / mu_eta2 / mu_eta3 for the link. Every generic-route derivative gates
// on this one predicate, so adding a family or a link to the ladders opens all
// of them at once instead of each carrying its own copy of the list.
inline bool generic_mu_route_exact(const std::string& family) {
    FamilyLink fl = parse_family_link(family);
    const bool fam_ok = mu_space_family_supported(fl.family);
    const bool link_ok = link_row(fl.link) != nullptr;
    return fam_ok && link_ok;
}

// Whether obs_grad_hess_for_family returns the exact observed curvature for
// this family, rather than delegating to a working weight that only
// approximates it.
//
// Everything the generic mu-space route covers is exact through the grad_mu
// ladder above, so this is the same predicate that gates the curvature
// derivatives -- one condition, not a second hand-kept list that can drift from
// the branches it describes.
//
// `t` is included even though its observed information redescends and goes
// NEGATIVE in the tails. That property is what keeps the Fisher form as the
// NEWTON weight, in grad_hess_for_family; nothing reads this function for a
// Newton step. What reads it is the mode-JACOBIAN solve, which is governed by
// the true curvature at the mode -- positive definite there because the mode is
// a local maximum, whatever individual observations contribute.
inline bool has_observed_curvature(const std::string& family) {
    return family_has(family, kFamObservedCurvature) ||
           generic_mu_route_exact(family);
}

// Whether the Newton working weight grad_hess_for_family returns already IS the
// observed curvature, so W_obs - w is the zero FUNCTION and every quantity built
// on the difference is exactly zero rather than merely small. True for a
// curvature that carries no y (poisson, binomial, the truncated poisson), for
// neg_binomial_2's explicit branch (which returns the observed form), for the
// canonical-link and constant-curvature members of the generic route, and for
// the generic-route family whose Newton weight is the observed form under
// every link (mu_route_weight_is_observed). A non-canonical link breaks it for
// the others: gaussian_log has a y-carrying observed curvature where
// gaussian_identity does not.
inline bool working_weight_is_observed(const std::string& family) {
    if (family_has(family, kFamWorkingIsObserved)) return true;
    FamilyLink fl = parse_family_link(family);
    if (mu_route_weight_is_observed(fl.family)) return true;
    return (fl.family == "gaussian" && fl.link == "identity") ||
           (fl.family == "lognormal" && fl.link == "identity") ||
           (fl.family == "poisson" && fl.link == "log") ||
           (fl.family == "binomial" && fl.link == "logit") ||
           (fl.family == "gamma" && fl.link == "inverse") ||
           (fl.family == "inverse_gaussian" && fl.link == "1mu2");
}

// Whether the family is a discrete count distribution, so log_lik_for_family at
// y = 0 is a log PROBABILITY and the zero-inflation mixture's y = 0 branch means
// something. The zero-truncated pair belongs here: P(Y = 0) is exactly zero,
// which is what degenerates the mixture into the hurdle model.
//
// Separate from has_observed_curvature(). The two coincided while only count
// families carried an observed curvature, and reading P(Y = 0) off a continuous
// density -- a finite log-DENSITY for gaussian, an infinite one for gamma or
// beta -- is the failure that coincidence was hiding.
// The discrete bases, as a list rather than a disjunction, so a caller that has
// to REPORT the set can enumerate the same thing the predicate tests instead of
// restating it. Everything zero inflation can be compiled over is in here by
// construction, since compiled_zi_supported() requires has_discrete_mass().
inline const std::vector<std::string>& discrete_mass_families() {
    static const std::vector<std::string> bases = [] {
        std::vector<std::string> out;
        for (const FamilyRow& r : kFamilyRows) {
            if (r.props & kFamDiscreteMass) out.emplace_back(r.code);
        }
        return out;
    }();
    return bases;
}

inline bool has_discrete_mass(const std::string& family) {
    return family_has(parse_family_link(family).family, kFamDiscreteMass);
}

// Score plus OBSERVED curvature -d2 log f / d eta2 at the realized y.
//
// grad_hess_for_family returns the Newton WORKING weight, which is chosen for
// positive-definiteness and so is the expected/moment form wherever the two
// differ. The zero-inflation mixture cannot use that: its y = 0 branch
// differentiates through P(Y = 0), so it needs the curvature of the actual
// log-density, not a Fisher stand-in. This is the C++ counterpart of
// .family_obs_weight() in R/family_loglik.R and is validated against it.
//
// For a family whose curvature carries no y -- poisson, binomial, the
// truncated pair -- observed and expected coincide identically and the
// delegation below is exact, not an approximation. neg_binomial_2 also
// coincides: neg_hess_log_lik_negbin already returns (y + phi) phi mu /
// (mu + phi)^2, the observed form.
// Whether a family code reaches a compiled branch at all. A code that does not
// is the programming error unknown_family_stop names, and the point of asking
// in advance is WHERE the error is raised: Rcpp::stop throws, and an exception
// leaving an OpenMP structured block is std::terminate rather than an R error,
// so every entry that puts a family dispatch inside tulpa_parallel_sum resolves
// the family and asks this on the calling thread first.
inline bool family_has_compiled_impl(const std::string& code) {
    if (family_kind(code) != FamilyKind::GENERIC) return true;
    return mu_space_family_supported(parse_family_link(code).family);
}

// The two families whose closed forms read a per-observation BOUND rather than
// the point response: interval_gaussian takes (lower, upper], truncated_gaussian
// takes the ceiling. Both have compiled log-density, score and curvature
// (log_lik_/grad_hess_interval_gaussian and their truncated counterparts), but
// neither has a mu-space parameterisation -- the bound, not mu, is what the
// density is a function of -- so family_has_compiled_impl(), which asks the
// mu-space ladder, answers false for them. A caller that reaches the closed
// forms through the response payload's bound arrays asks this instead.
inline bool family_reads_response_bounds(const std::string& code) {
    return family_has(code, kFamReadsBounds);
}

inline GradHess obs_grad_hess_for_family(
    double y, int n_trials, double eta,
    const std::string& family, double phi,
    double phi2 = std::numeric_limits<double>::quiet_NaN()
) {
    if (family == "neg_binomial_1") {
        // Differentiating the score s = r (psi(y+r) - psi(r) - log1p(phi))
        // with dr/deta = r gives -ds/deta = -s + r^2 (psi'(r) - psi'(y+r)).
        // Unlike neg_binomial_2 this does not agree with the working weight
        // even in expectation -- see the note under its grad_hess branch.
        const double mu = std::max(tulpa_linalg::safe_exp(eta), 1e-15);
        const double r  = mu / phi;
        const double s  = r * (polygamma_rising_difference(0, (int)y, r)
                               - std::log1p(phi));
        return {s, -s - r * r * polygamma_rising_difference(1, (int)y, r)};
    }
    if (family == "truncated_neg_binomial_2") {
        // The truncated density is the NB2 density minus log P(Y > 0), so the
        // curvature is the untruncated OBSERVED curvature plus d2 log P / d eta2.
        // (truncated_poisson's untruncated curvature carries no y, so its
        // observed form already equals the working weight and falls through.)
        const double mu = std::max(tulpa_linalg::safe_exp(eta), 1e-15);
        double a, da, d2a;
        truncation_shape(family, mu, phi, &a, &da, &d2a);
        const TruncationTerm t = truncation_term(a, da, d2a);
        return {grad_log_lik_negbin((int)y, eta, phi) - t.dlog_p,
                neg_hess_log_lik_negbin((int)y, eta, phi) + t.d2log_p};
    }
    if (family == "beta_binomial") {
        // Differentiating the exact score phi (psi(y+a) - psi(a) - psi(n-y+b)
        // + psi(b)) dmu, with a = mu phi, b = (1-mu) phi and a + b = phi free of
        // eta. The working weight is the moment form n mu(1-mu) / D instead, so
        // the two differ per observation AND in expectation.
        double mu = linkinv(eta, "logit");
        mu = clamp_mu_unit(mu);
        const double a = mu * phi, b = (1.0 - mu) * phi;
        const double dmu = mu * (1.0 - mu), n = (double)n_trials;
        const double grad = phi * (polygamma_rising_difference(0, (int)y, a)
                                   - polygamma_rising_difference(0, n_trials - (int)y, b)) * dmu;
        const double tg = -polygamma_rising_difference(1, (int)y, a)
                          - polygamma_rising_difference(1, n_trials - (int)y, b);
        return {grad, phi * phi * tg * dmu * dmu - (1.0 - 2.0 * mu) * grad};
    }
    if (family == "t") {
        // Differentiating the exact score (nu+1) d / D with d = y - eta and
        // D = nu phi^2 + d^2 gives (nu+1)(nu phi^2 - d^2) / D^2 -- the
        // redescending observed information, negative once |d| exceeds the
        // scale. grad_hess_for_family keeps the constant Fisher form for Newton
        // for exactly that reason; this is the true curvature the mode Jacobian
        // is governed by.
        const double nu = student_t_df(phi2);
        const double d = y - eta;
        const double D = nu * phi * phi + d * d;
        return {(nu + 1.0) * d / D,
                (nu + 1.0) * (nu * phi * phi - d * d) / (D * D)};
    }
    if (family == "tweedie") {
        // EDM score (y - mu) mu^(1-p) / phi through the log link; differentiating
        // it gives mu^(1-p) [mu + (p-1)(y - mu)] / phi, which is
        // mu(2-p) + (p-1) y over phi mu^(p-1) -- positive for every y >= 0 with
        // p in (1, 2). At y = mu it collapses to the registered working weight.
        const TweedieParams tw = tweedie_params(phi2, eta);
        const double p = tw.p, mu = tw.mu;
        const double m1p = std::pow(mu, 1.0 - p);
        return {(y - mu) * m1p / phi,
                m1p * (mu + (p - 1.0) * (y - mu)) / phi};
    }
    if (generic_mu_route_exact(family) && !working_weight_is_observed(family)) {
        // -l'' = -(L'' u^2 + L' u1) at the realized y, against the working
        // weight u^2 / V the Fisher route returns. Where the link is canonical
        // or the curvature carries no y the two are the same function, and the
        // delegation below is both exact and cheaper -- taking this branch there
        // would leave the difference at rounding noise rather than at zero.
        FamilyLink fl = parse_family_link(family);
        double mu = linkinv(eta, fl.link);
        mu = clamp_mu_for_family(mu, fl.family);
        const double u  = mu_eta(eta, fl.link);
        const double u1 = mu_eta2(eta, fl.link);
        const double g  = grad_mu(y, mu, phi, fl.family, n_trials);
        const double gp = dgrad_mu_dmu(y, mu, phi, fl.family, n_trials);
        return {g * u, obs_neg_hess_mu_route(g, gp, u, u1)};
    }
    return grad_hess_for_family(y, n_trials, eta, family, phi, phi2);
}

// Grouped beta sufficient statistics. A set of n exchangeable Beta(mu*phi,
// (1-mu)*phi) observations sharing one linear predictor. Raw responses retain
// the small residuals used by the Stirling deviance at a large precision.
struct BetaObservation {
    double y, log_y, log_1my;
    explicit BetaObservation(double value)
        : y(value), log_y(std::log(value)), log_1my(std::log1p(-value)) {}
};

inline double log_lik_beta_grouped(const std::vector<BetaObservation>& responses,
                                   double eta, double phi) {
    const double mu = clamp_mu_unit(linkinv(eta, "logit"));
    double ll = responses.size() * math::beta_log_normalizer(mu, 1-mu, phi);
    for (const auto& y : responses)
        ll += math::beta_log_response(y.y, mu, 1-mu, phi, y.log_y, y.log_1my);
    return ll;
}

inline GradHess grad_hess_beta_grouped(const std::vector<BetaObservation>& responses,
                                       double eta, double phi) {
    double mu  = linkinv(eta, "logit");
    double dmu = mu_eta(eta, "logit");
    mu = clamp_mu_unit(mu);
    double g_mu = 0;
    for (const auto& y : responses) g_mu += math::beta_mu_score(y.y, mu, phi);
    const double gp = (double)responses.size() * dgrad_mu_dmu(0.0, mu, phi, "beta", 1);
    return { g_mu * dmu, obs_neg_hess_mu_route(g_mu, gp, dmu, mu_eta2(eta, "logit")) };
}

// Interval-censored Gaussian latent (ordered-probit with KNOWN thresholds). The
// latent value is Normal(eta, sigma^2) and the observation records only that it
// fell in the half-open interval (lower, upper]; lower = -Inf / upper = +Inf are
// the open outer classes. A finite lower == upper records the value itself: the
// row contributes the Gaussian DENSITY there, so one response vector carries
// exact, left-, right- and interval-censored rows (the Tobit / survreg
// gaussian likelihood). With phi = sigma this is the discrete-class sibling of
// the gaussian arm: the log-density is the probability MASS of the observed
// class, P = Phi((upper - eta)/sigma) - Phi((lower - eta)/sigma), so the score is
// a genuine PMF over classes with no change-of-variable Jacobian. P(eta) is
// log-concave in eta (a convolution of the interval indicator with a log-concave
// density, Prekopa), so -d2 logP/d eta2 >= 0 and Newton needs no Fisher fallback.
//
//   d logP/d eta = (phi(zl) - phi(zu)) / (sigma * P)
//   -d2 logP/d eta2 = g^2 - (zl phi(zl) - zu phi(zu)) / (sigma^2 P)
//
// with zl = (lower - eta)/sigma, zu = (upper - eta)/sigma, phi the standard
// normal density (0 at +/-Inf, as is z phi(z)). Everything is formed in log
// space: the mass is differenced in whichever tail keeps its exponent, and the
// two ratios are exponentiated only after the subtraction, so an eta many sigma
// from the class still reports the gradient that points back toward it.
// A real number carried as a sign and a log magnitude, so a difference of two
// quantities that both underflow on the natural scale can still be formed and
// divided by a third that underflows with them.
struct SignedLog {
    double sign;     // -1, 0 or +1
    double log_mag;  // log |value|; -Inf when the value is zero
};

// exp(la) - exp(lb).
inline SignedLog signed_log_diff(double la, double lb) {
    if (la == lb) return SignedLog{0.0, R_NegInf};
    const bool a_bigger = la > lb;
    const double hi = a_bigger ? la : lb;
    const double lo = a_bigger ? lb : la;
    return SignedLog{a_bigger ? 1.0 : -1.0,
                     hi + tulpa::math::log1m_exp(hi - lo)};
}

inline SignedLog signed_log_add(const SignedLog& a, const SignedLog& b) {
    if (a.sign == 0.0) return b;
    if (b.sign == 0.0) return a;
    if (a.sign == b.sign) {
        const double hi = a.log_mag > b.log_mag ? a.log_mag : b.log_mag;
        const double lo = a.log_mag > b.log_mag ? b.log_mag : a.log_mag;
        return SignedLog{a.sign, hi + std::log1p(std::exp(lo - hi))};
    }
    const SignedLog d = signed_log_diff(a.log_mag, b.log_mag);
    return SignedLog{d.sign * a.sign, d.log_mag};
}

struct IntervalGaussian {
    double ll;        // log P
    double grad;      // d logP / d eta
    double neg_hess;  // -d2 logP / d eta2  (>= 0)
};

inline IntervalGaussian interval_gaussian_core(double lower, double upper,
                                               double eta, double sigma) {
    using tulpa::math::portable_dnorm_log;
    using tulpa::math::portable_pnorm;
    using tulpa::math::portable_pnorm_log;

    const double inv_s = 1.0 / sigma;
    const bool lo_open = !R_finite(lower);   // -Inf
    const bool hi_open = !R_finite(upper);   // +Inf
    // An interval carrying no mass -- upper below lower -- is outside the
    // support: -Inf is what the line search refuses, so the solve backtracks
    // off it instead of reporting it as a mode.
    if (upper < lower) return { R_NegInf, 0.0, kCensoredCurvFloor };
    if (!lo_open && !hi_open && lower == upper) {
        // An exactly observed value: the density, with the -log(sigma) the
        // mass of a censored row does not carry.
        const double z = (lower - eta) * inv_s;
        return { portable_dnorm_log(z) - std::log(sigma), z * inv_s,
                 inv_s * inv_s };
    }
    const double zl = lo_open ? R_NegInf : (lower - eta) * inv_s;
    const double zu = hi_open ? R_PosInf : (upper - eta) * inv_s;

    // log P = log(Phi(zu) - Phi(zl)), differenced in whichever tail keeps its
    // exponent: below the median both pieces are read from the lower tail,
    // above it both from the upper, and a straddling interval carries mass of
    // order one in both so the natural-scale difference is well conditioned.
    // Differencing the probabilities themselves and flooring the result gives a
    // finite log, a zero gradient and a floored curvature once both tails
    // underflow -- a plateau of the floor, which the convergence test reads as
    // a mode and the line search accepts because it is finite.
    double logP;
    if (lo_open && hi_open) {
        logP = 0.0;
    } else if (lo_open) {
        logP = portable_pnorm_log(zu);
    } else if (hi_open) {
        logP = portable_pnorm_log(-zl);
    } else if (zu <= 0.0) {
        logP = signed_log_diff(portable_pnorm_log(zu),
                               portable_pnorm_log(zl)).log_mag;
    } else if (zl >= 0.0) {
        logP = signed_log_diff(portable_pnorm_log(-zl),
                               portable_pnorm_log(-zu)).log_mag;
    } else {
        const double P = portable_pnorm(zu) - portable_pnorm(zl);
        logP = P > 0.0 ? std::log(P) : R_NegInf;
    }

    // Mass that underflows to zero is outside the support the same way.
    if (!(logP > R_NegInf)) return { R_NegInf, 0.0, kCensoredCurvFloor };

    const double lpl = lo_open ? R_NegInf : portable_dnorm_log(zl);
    const double lpu = hi_open ? R_NegInf : portable_dnorm_log(zu);

    // dP/deta = (phi(zl) - phi(zu)) / sigma, formed from the logs so the ratio
    // to P stays finite where both densities underflow individually.
    const SignedLog dP = signed_log_diff(lpl, lpu);
    const double g = (dP.sign == 0.0)
        ? 0.0
        : dP.sign * std::exp(dP.log_mag - logP) * inv_s;

    // d2P/deta2 = (zl phi(zl) - zu phi(zu)) / sigma^2, with the minus of the
    // second term carried in its sign. z phi(z) -> 0 as |z| -> Inf, the limit
    // an open bound takes.
    const SignedLog t_l = (lo_open || !R_finite(zl) || zl == 0.0)
        ? SignedLog{0.0, R_NegInf}
        : SignedLog{zl > 0.0 ? 1.0 : -1.0, std::log(std::fabs(zl)) + lpl};
    const SignedLog t_u = (hi_open || !R_finite(zu) || zu == 0.0)
        ? SignedLog{0.0, R_NegInf}
        : SignedLog{zu > 0.0 ? -1.0 : 1.0, std::log(std::fabs(zu)) + lpu};
    const SignedLog d2P = signed_log_add(t_l, t_u);
    const double Pdd_over_P = (d2P.sign == 0.0)
        ? 0.0
        : d2P.sign * std::exp(d2P.log_mag - logP) * inv_s * inv_s;

    double nh = g * g - Pdd_over_P;
    if (nh < kCensoredCurvFloor) nh = kCensoredCurvFloor;

    return { logP, g, nh };
}

inline double log_lik_interval_gaussian(double lower, double upper,
                                        double eta, double sigma) {
    return interval_gaussian_core(lower, upper, eta, sigma).ll;
}

inline GradHess grad_hess_interval_gaussian(double lower, double upper,
                                            double eta, double sigma) {
    const IntervalGaussian r = interval_gaussian_core(lower, upper, eta, sigma);
    return { r.grad, r.neg_hess };
}

// Truncated Gaussian latent. The latent response is Normal(eta, sigma^2)
// CONDITIONED on t_lower <= y <= t_upper, known bounds on the response scale
// (-Inf / +Inf => that side untruncated). This is a truncated GAUSSIAN: it
// operates on the response it is given, exactly as the plain gaussian family
// does, so a consumer gets a truncated-LOGNORMAL by feeding it log(cover) with
// t_upper = log(ceiling) (the -log y Jacobian is the consumer's, added outside
// the engine). Truncation conditions the sampling law, where censoring records
// an interval, and the two share one quantity: the retained mass is the
// interval mass P(eta) = Phi(b) - Phi(a), a = (t_lower - eta)/sigma,
// b = (t_upper - eta)/sigma, which interval_gaussian_core already forms in log
// space with its score and curvature. So
//
//   ll           = log N(y; eta, sigma^2) - log P(eta)
//   d ll/d eta   = z / sigma - d log P / d eta
//   -d2/d eta2   = 1 / sigma^2 - (-d2 log P / d eta2)
//
// with z = (y - eta)/sigma. The curvature is Var(truncated normal) / sigma^4,
// positive for any bounds with t_lower < t_upper, so Newton needs no Fisher
// fallback; it is floored at the flat far tail, mirroring the interval core.
// With both bounds open this is the gaussian arm exactly.
struct TruncatedGaussian {
    double ll;        // log density of the truncated Gaussian (no response Jacobian)
    double grad;      // d logf / d eta
    double neg_hess;  // -d2 logf / d eta2  (>= 0)
};

inline TruncatedGaussian truncated_gaussian_core(double y, double t_lower,
                                                 double t_upper, double eta,
                                                 double sigma) {
    const double inv_s = 1.0 / sigma;
    const double z = (y - eta) * inv_s;
    const double ll_gauss = -0.5 * std::log(2.0 * M_PI * sigma * sigma)
                            - 0.5 * z * z;
    if (!R_finite(t_lower) && !R_finite(t_upper)) {
        return { ll_gauss, z * inv_s, inv_s * inv_s };
    }
    const IntervalGaussian m =
        interval_gaussian_core(t_lower, t_upper, eta, sigma);
    double nh = inv_s * inv_s - m.neg_hess;
    if (nh < kCensoredCurvFloor) nh = kCensoredCurvFloor;
    return { ll_gauss - m.ll, z * inv_s - m.grad, nh };
}

inline double log_lik_truncated_gaussian(double y, double t_lower,
                                         double t_upper, double eta,
                                         double sigma) {
    return truncated_gaussian_core(y, t_lower, t_upper, eta, sigma).ll;
}

inline GradHess grad_hess_truncated_gaussian(double y, double t_lower,
                                             double t_upper, double eta,
                                             double sigma) {
    const TruncatedGaussian r =
        truncated_gaussian_core(y, t_lower, t_upper, eta, sigma);
    return { r.grad, r.neg_hess };
}

inline double compute_total_log_lik(
    const Rcpp::NumericVector& y, const Rcpp::IntegerVector& n_trials,
    const Rcpp::NumericVector& eta, int N,
    const std::string& family, double phi, int n_threads
) {
    // Both stops below run on the calling thread BEFORE the parallel region —
    // the per-observation stop inside an omp reduction body would escape the
    // structured block, which is std::terminate. This entry carries no phi2, so
    // tweedie (which requires the variance power) can never evaluate here; an
    // unregistered family would reach unknown_family_stop from log_lik_mu.
    if (family == "tweedie") {
        tulpa::stop("family 'tweedie' needs phi2 (the variance power p); "
                   "route it through the LikelihoodSpec path, which carries "
                   "phi2.");
    }
    if (!family_has_compiled_impl(family)) {
        unknown_family_stop("compute_total_log_lik", family);
    }
    // Resolving once also takes the family_kind ladder and the link parse out
    // of the per-observation body.
    const FamilyResolved fr = resolve_family(family);
    const double phi2 = std::numeric_limits<double>::quiet_NaN();
    return tulpa_parallel_sum(n_threads, N, [&](int i) {
        return log_lik_for_family(
            y[i], n_trials[i], eta[i], fr, phi, phi2,
            log_lik_const_for_kind(y[i], n_trials[i], fr.kind));
    });
}

// The same sum with the family resolved and its eta-independent per-observation
// terms already evaluated. This is the form the Newton line
// search reaches, so nothing in the loop body touches a string or an lgamma
// that does not move with eta; FamilyLogLik below owns the precompute.
inline double compute_total_log_lik(
    const Rcpp::NumericVector& y, const Rcpp::IntegerVector& n_trials,
    const Rcpp::NumericVector& eta, int N,
    const FamilyResolved& fr, const double* ll_const, double phi, int n_threads
) {
    // Raised on the calling thread, ahead of the parallel region: see the
    // entry above.
    if (fr.kind == FamilyKind::TWEEDIE) {
        tulpa::stop("family 'tweedie' needs phi2 (the variance power p); "
                   "route it through the LikelihoodSpec path, which carries "
                   "phi2.");
    }
    if (!family_has_compiled_impl(fr.code)) {
        unknown_family_stop("compute_total_log_lik", fr.code);
    }
    const double phi2 = std::numeric_limits<double>::quiet_NaN();
    // This is the sum the Newton line search reaches, so it is evaluated once
    // per objective evaluation: at one thread tulpa_parallel_sum reduces
    // serially rather than entering libgomp for a team of one. Index order,
    // and therefore the sum, is the same on both routes.
    return tulpa_parallel_sum(n_threads, N, [&](int i) {
        return log_lik_for_family(y[i], n_trials[i], eta[i], fr, phi, phi2,
                                  ll_const[i]);
    });
}

// Data log-likelihood as a functor of the current linear predictor eta.
//
// The shared Newton loop (laplace_newton_solve_ll) reads the data log-lik
// only through a callable `double(const Rcpp::NumericVector& eta)`, so the
// likelihood is no longer baked into the loop as a family enum. This functor
// is the built-in-family value of that callable: a single source of truth that
// the family-enum mode finders pass while the LikelihoodSpec path passes its
// own spec.ll_double-backed functor. The borrowed pointers must outlive the
// fit.
struct FamilyLogLik {
    const Rcpp::NumericVector* y = nullptr;
    const Rcpp::IntegerVector* n_trials = nullptr;
    int N = 0;
    std::string family;
    double phi = 1.0;
    int n_threads = 1;
    // Resolved once by prepare(); until it runs the string ladder is taken, so
    // a construction site that forgets the call gets the same arithmetic and
    // the old speed rather than a wrong constant.
    FamilyResolved fam;
    std::vector<double> ll_const;
    bool prepared = false;

    void prepare() {
        if (!y || N <= 0) return;
        fam = resolve_family(family);
        ll_const.resize((size_t)N);
        for (int i = 0; i < N; i++) {
            const int nt = n_trials ? (*n_trials)[i] : 1;
            ll_const[(size_t)i] = log_lik_const_for_kind((*y)[i], nt, fam.kind);
        }
        prepared = true;
    }

    double operator()(const Rcpp::NumericVector& eta) const {
        if (!prepared) {
            return compute_total_log_lik(*y, *n_trials, eta, N, family, phi,
                                         n_threads);
        }
        return compute_total_log_lik(*y, *n_trials, eta, N, fam,
                                     ll_const.data(), phi, n_threads);
    }
};

} // namespace tulpa

#endif // TULPA_LAPLACE_FAMILY_LINK_H
