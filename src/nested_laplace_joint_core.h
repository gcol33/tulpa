// nested_laplace_joint_core.h
// Shared bookkeeping for joint multi-likelihood nested Laplace backends.
//
// The per-arm latent-vector layout (parsed[k].beta_start, .re_start, .p,
// .n_re_groups, sigma_re, tau_re) and the per-arm β/RE priors are factored
// here so every joint backend can reuse them. The inner Newton itself
// lives in nested_laplace_joint_multi.h, which consumes the
// ParsedArm/JointArm vectors built by parse_joint_arms() below alongside a
// std::vector<LatentBlock> describing the spatial prior(s).

#ifndef TULPA_NESTED_LAPLACE_JOINT_CORE_H
#define TULPA_NESTED_LAPLACE_JOINT_CORE_H

#include "laplace_core.h"
#include "tulpa_stop.h"
#include "laplace_newton_joint.h"
#include "laplace_re_priors.h"
#include "sparse_hessian.h"
#include "tulpa/nested_likelihood.h"
#include <Rcpp.h>
#include <vector>

namespace tulpa {

// One arm parsed out of the R-side `arms_list`. Owns its Rcpp objects so
// the per-grid-point lambdas can capture references safely.
struct ParsedArm {
    Rcpp::NumericMatrix X;            // [N_arm x p_arm], column-major
    Rcpp::NumericVector re_idx;       // [N_arm], 1-based; 0/NA -> no RE
    Rcpp::IntegerVector spatial_idx;  // [N_arm], 1-based
    int                 p;
    int                 n_re_groups;
    double              sigma_re;
    int                 beta_start;   // offset into joint x where this arm's beta begins
    int                 re_start;     // offset for this arm's RE block
    double              tau_re;
    // Optional per-coefficient Gaussian beta prior (length p each). When set,
    // overrides the scalar `tau_beta` default in the prior helpers below: the
    // consumer supplies an informative intercept prior to break the occupancy
    // psi-p identifiability ridge on the coupled arm. Empty -> fall back to the
    // weak scalar default (back-compatible).
    Rcpp::NumericVector beta_prior_mean;
    Rcpp::NumericVector beta_prior_prec;
    // Optional per-observation fixed offset on this arm's linear predictor
    // (eta = offset + X beta + RE + blocks). Length N_arm when set; empty ->
    // no offset (treated as zero). Read by every joint compute_eta site.
    Rcpp::NumericVector offset;
    // True for an arm of rows the predictor is only read at (predict() at new
    // rows, `predict_rows` on the R arm): no fit runs on it, so no centering
    // constant is folded into its design and its columns are not checked
    // against a block's alias weight.
    bool predict_rows = false;
};

// One fixed-effect coordinate per arm for the likelihood-domain start search.
static inline std::vector<int> joint_feasible_start_coords(
    const std::vector<ParsedArm>& parsed) {
    std::vector<int> coords;
    for (const auto& arm : parsed)
        if (arm.p > 0) coords.push_back(arm.beta_start);
    return coords;
}

// A fixed-effect prior written onto an arm in the per-coefficient form the
// joint drivers read (`beta_prior_mean` / `beta_prior_prec`). An empty prior
// leaves the arm on the default.
inline void apply_beta_prior(ParsedArm& pa, const BetaPrior& bp) {
    if (bp.tau.empty()) return;
    pa.beta_prior_mean = Rcpp::NumericVector(bp.mean.begin(), bp.mean.end());
    pa.beta_prior_prec = Rcpp::NumericVector(bp.tau.begin(), bp.tau.end());
}

// Parse the R-side arms_list into ParsedArm + JointArm vectors and assign
// (beta_start, re_start) offsets. Returns the running latent dimension
// after all per-arm blocks; the caller appends the spatial block(s).
inline int parse_joint_arms(
    const Rcpp::List& arms_list,
    std::vector<ParsedArm>& parsed_out,
    std::vector<JointArm>&  arms_out
) {
    int n_arms = arms_list.size();
    if (n_arms < 1) tulpa::stop("arms_list must contain at least one arm.");

    parsed_out.assign(n_arms, ParsedArm{});
    arms_out.assign(n_arms,   JointArm{});

    int n_x_running = 0;
    for (int k = 0; k < n_arms; k++) {
        Rcpp::List a = arms_list[k];
        ParsedArm& pa = parsed_out[k];
        pa.X           = Rcpp::as<Rcpp::NumericMatrix>(a["X"]);
        pa.re_idx      = Rcpp::as<Rcpp::NumericVector>(a["re_idx"]);
        pa.spatial_idx = Rcpp::as<Rcpp::IntegerVector>(a["spatial_idx"]);
        pa.p           = pa.X.ncol();
        pa.n_re_groups = Rcpp::as<int>(a["n_re_groups"]);
        pa.sigma_re    = Rcpp::as<double>(a["sigma_re"]);
        pa.tau_re      = (pa.n_re_groups > 0)
                         ? 1.0 / (pa.sigma_re * pa.sigma_re + RE_VARIANCE_FLOOR)
                         : 0.0;
        pa.beta_start  = n_x_running;
        n_x_running   += pa.p;
        if (a.containsElementNamed("predict_rows")) {
            pa.predict_rows = Rcpp::as<bool>(a["predict_rows"]);
        }

        // Optional per-coefficient beta prior (mean + precision). Length must
        // match pa.p when supplied; absence leaves the empty vectors that the
        // prior helpers read as "use the scalar tau_beta default".
        if (a.containsElementNamed("beta_prior_mean")) {
            pa.beta_prior_mean =
                Rcpp::as<Rcpp::NumericVector>(a["beta_prior_mean"]);
            if ((int)pa.beta_prior_mean.size() != pa.p) {
                tulpa::stop("Arm %d: length(beta_prior_mean) (%d) != p (%d).",
                           {k + 1, (int)pa.beta_prior_mean.size(), pa.p});
            }
            for (int j = 0; j < pa.p; j++) {
                if (!R_finite(pa.beta_prior_mean[j])) {
                    tulpa::stop("Arm %d: beta_prior_mean[%d] is %g; a prior mean "
                               "must be finite.",
                               {k + 1, j + 1, pa.beta_prior_mean[j]});
                }
            }
        }
        if (a.containsElementNamed("beta_prior_prec")) {
            pa.beta_prior_prec =
                Rcpp::as<Rcpp::NumericVector>(a["beta_prior_prec"]);
            if ((int)pa.beta_prior_prec.size() != pa.p) {
                tulpa::stop("Arm %d: length(beta_prior_prec) (%d) != p (%d).",
                           {k + 1, (int)pa.beta_prior_prec.size(), pa.p});
            }
            // A precision is finite and strictly positive. Zero reads as "no
            // prior on this coefficient" to the gradient and the Hessian (both
            // contributions vanish) but sends the log-prior to -Inf through
            // log(prec), which drops the whole cell out of the grid
            // integration; a negative entry removes curvature from the Newton
            // system and makes the cell's log-marginal NaN. Neither is a
            // spelling of "leave this coefficient unpenalized" -- omitting the
            // vector is, and that applies the default DEFAULT_TAU_BETA prior.
            for (int j = 0; j < pa.p; j++) {
                const double prec = pa.beta_prior_prec[j];
                if (!R_finite(prec) || prec <= 0.0) {
                    tulpa::stop("Arm %d: beta_prior_prec[%d] is %g; every entry "
                               "must be finite and strictly positive. Omit "
                               "`beta_prior_prec` on this arm to leave its "
                               "coefficients on the weak default ridge.",
                               {k + 1, j + 1, prec});
                }
            }
        }
        // A fixed-effect prior in the front doors' form, list(mean =, sd =) of
        // length p, where sd = Inf leaves a coefficient unpenalized
        // (read_beta_prior). It replaces the per-coefficient pair above.
        if (a.containsElementNamed("beta_prior") && !Rf_isNull(a["beta_prior"])) {
            if (a.containsElementNamed("beta_prior_mean") ||
                a.containsElementNamed("beta_prior_prec")) {
                tulpa::stop("Arm %d: pass `beta_prior` or the pair "
                           "`beta_prior_mean` / `beta_prior_prec`, not both.",
                           {k + 1});
            }
            apply_beta_prior(pa, read_beta_prior(
                Rcpp::as<Rcpp::List>(a["beta_prior"]), pa.p));
        }
        // Optional per-observation fixed offset on the linear predictor. Length
        // must match this arm's N (validated after arms_out[k].N is set below).
        if (a.containsElementNamed("offset") &&
            !Rf_isNull(a["offset"])) {
            pa.offset = Rcpp::as<Rcpp::NumericVector>(a["offset"]);
        }

        arms_out[k].y        = Rcpp::as<Rcpp::NumericVector>(a["y"]);
        arms_out[k].n_trials = Rcpp::as<Rcpp::IntegerVector>(a["n_trials"]);
        arms_out[k].family   = Rcpp::as<std::string>(a["family"]);
        arms_out[k].phi      = Rcpp::as<double>(a["phi"]);
        arms_out[k].N        = (int)arms_out[k].y.size();
        // Optional per-observation likelihood weight, scaling row i's
        // log-density, score and Fisher curvature alike
        // (BuiltinFamilyResponse::weights).
        if (a.containsElementNamed("weights") && !Rf_isNull(a["weights"])) {
            Rcpp::NumericVector w = Rcpp::as<Rcpp::NumericVector>(a["weights"]);
            if ((int)w.size() != arms_out[k].N) {
                tulpa::stop("Arm %d: length(weights) (%d) must equal length(y) "
                           "(%d).", {k + 1, (int)w.size(), arms_out[k].N});
            }
            for (int i = 0; i < arms_out[k].N; i++) {
                if (!R_finite(w[i]) || w[i] < 0.0) {
                    tulpa::stop("Arm %d: weights[%d] is %g; every weight must be "
                               "finite and non-negative.", {k + 1, i + 1, w[i]});
                }
            }
            arms_out[k].weights = w;
        }
        // Optional second dispersion of a built-in family (Student-t df,
        // Tweedie power), conditioned on rather than integrated.
        if (a.containsElementNamed("phi2") && !Rf_isNull(a["phi2"])) {
            arms_out[k].phi2 = Rcpp::as<double>(a["phi2"]);
        }
        // A model-supplied likelihood (an XPtr<NestedLikelihood> built in a
        // model package's C++, e.g. tulpaObs occupancy) replaces the built-in
        // `family` for this arm: the inner solve reads its per-observation
        // score, Fisher weight and log-likelihood from the spec. The R list
        // holds the pointer, and with it the spec and its response storage,
        // for the duration of the call.
        if (a.containsElementNamed("likelihood") && !Rf_isNull(a["likelihood"])) {
            Rcpp::XPtr<NestedLikelihood> lk(Rcpp::as<SEXP>(a["likelihood"]));
            const LikelihoodSpec* spec = lk->spec;
            if (spec == nullptr)
                tulpa::stop("Arm %d: `likelihood` has a null spec.", {k + 1});
            // abi_version is the spec's first field, so it is read at the same
            // offset whatever layout the model package was compiled against;
            // no other field is trusted until it matches.
            if (spec->abi_version != TULPA_ABI_VERSION)
                tulpa::stop("Arm %d: `likelihood` was compiled against tulpa ABI "
                            "version %d, but tulpa is version %d. Reinstall the "
                            "model package against this tulpa.",
                            {k + 1, spec->abi_version, TULPA_ABI_VERSION});
            if (spec->n_processes != 1)
                tulpa::stop("Arm %d: `likelihood` declares %d linear predictors; "
                            "the nested-Laplace arm fits one.",
                            {k + 1, spec->n_processes});
            if (spec->ll_double == nullptr || spec->eta_weights_fn == nullptr)
                tulpa::stop("Arm %d: `likelihood` needs both ll_double and "
                            "eta_weights_fn.", {k + 1});
            arms_out[k].spec          = lk->spec;
            arms_out[k].response_data = lk->response_data;
        }
        // Raw grouped responses preserve the relative residuals.
        if (a.containsElementNamed("slog_y") || a.containsElementNamed("slog_1my"))
            tulpa::stop("Arm %d: grouped beta requires raw responses in beta_y.", {k+1});
        if (a.containsElementNamed("beta_y") && !Rf_isNull(a["beta_y"])) {
            const auto groups = Rcpp::as<std::vector<std::vector<double>>>(a["beta_y"]);
            if ((int)groups.size() != arms_out[k].N)
                tulpa::stop("Arm %d: length(beta_y) must equal length(y).", {k+1});
            for (int i = 0; i < arms_out[k].N; ++i) {
                const auto& ys = groups[i];
                if ((int)ys.size() != arms_out[k].n_trials[i] || ys.empty())
                    tulpa::stop("Arm %d: beta_y group sizes must equal n_trials.", {k+1});
                std::vector<BetaObservation> cache;
                cache.reserve(ys.size());
                for (double y : ys) {
                    if (!(y > 0 && y < 1))
                        tulpa::stop("Arm %d: beta_y responses must be in (0, 1).", {k+1});
                    cache.emplace_back(y);
                }
                arms_out[k].beta_y.push_back(std::move(cache));
            }
        }
        // Optional interval-censored Gaussian bounds (ordinal cover). When
        // supplied they must match this arm's N; the built-in interval_gaussian
        // spec then reads (lower, upper) instead of the point response y.
        if (a.containsElementNamed("lower") && !Rf_isNull(a["lower"])) {
            arms_out[k].lower = Rcpp::as<Rcpp::NumericVector>(a["lower"]);
            arms_out[k].upper = Rcpp::as<Rcpp::NumericVector>(a["upper"]);
            if ((int)arms_out[k].lower.size() != arms_out[k].N ||
                (int)arms_out[k].upper.size() != arms_out[k].N) {
                tulpa::stop("Arm %d: length(lower)/length(upper) must equal "
                           "length(y) (%d).", {k + 1, arms_out[k].N});
            }
        }
        // Optional truncation bounds (truncated_gaussian; e.g. a truncated
        // lognormal cover arm). Each supplied one must match this arm's N; the
        // built-in truncated_gaussian spec reads (y, trunc_lower, trunc_upper),
        // an absent side or an infinite entry leaving that side untruncated.
        for (const char* nm : {"trunc_lower", "trunc_upper"}) {
            if (!a.containsElementNamed(nm) || Rf_isNull(a[nm])) continue;
            Rcpp::NumericVector v = Rcpp::as<Rcpp::NumericVector>(a[nm]);
            if ((int)v.size() != arms_out[k].N) {
                tulpa::stop("Arm %d: length(%s) must equal length(y) (%d).",
                           {k + 1, nm, arms_out[k].N});
            }
            if (std::string(nm) == "trunc_lower") arms_out[k].trunc_lower = v;
            else                                  arms_out[k].trunc_upper = v;
        }
        if (pa.offset.size() != 0 && (int)pa.offset.size() != arms_out[k].N) {
            tulpa::stop("Arm %d: length(offset) (%d) != N (%d).",
                       {k + 1, (int)pa.offset.size(), arms_out[k].N});
        }
        // Per-arm field coefficient (default 1.0). R side parses the user-
        // facing `field_coef` into the resolved scalar `field_coef_const`
        // before calling. See R/nested_laplace_joint_helpers.R's
        // `.normalise_arm_field_coef`.
        arms_out[k].field_coef = a.containsElementNamed("field_coef_const")
                                  ? Rcpp::as<double>(a["field_coef_const"])
                                  : 1.0;
        // Per-arm cell coupling. When `coupled` is true, the inner Newton
        // dispatches this arm's per-cell contribution to the registered
        // CellCouplingSpec instead of summing per-obs through the family.
        // `cell_obs_map` is 1-based; length is validated against arms[k].N
        // below.
        arms_out[k].coupled = a.containsElementNamed("coupled")
                              ? Rcpp::as<bool>(a["coupled"])
                              : false;
        if (arms_out[k].coupled) {
            if (!a.containsElementNamed("cell_obs_map")) {
                tulpa::stop("Arm %d: coupled = TRUE requires `cell_obs_map`.",
                           {k + 1});
            }
            arms_out[k].cell_obs_map =
                Rcpp::as<Rcpp::IntegerVector>(a["cell_obs_map"]);
        }

        int N_k = arms_out[k].N;
        if ((int)pa.X.nrow() != N_k) {
            tulpa::stop("Arm %d: nrow(X) (%d) != length(y) (%d).",
                       {k + 1, (int)pa.X.nrow(), N_k});
        }
        if ((int)arms_out[k].n_trials.size() != N_k) {
            tulpa::stop("Arm %d: length(n_trials) (%d) != length(y) (%d).",
                       {k + 1, (int)arms_out[k].n_trials.size(), N_k});
        }
        if ((int)pa.re_idx.size() != N_k) {
            tulpa::stop("Arm %d: length(re_idx) (%d) != length(y) (%d).",
                       {k + 1, (int)pa.re_idx.size(), N_k});
        }
        if ((int)pa.spatial_idx.size() != N_k) {
            tulpa::stop("Arm %d: length(spatial_idx) (%d) != length(y) (%d).",
                       {k + 1, (int)pa.spatial_idx.size(), N_k});
        }
        if (arms_out[k].coupled &&
            (int)arms_out[k].cell_obs_map.size() != N_k) {
            tulpa::stop("Arm %d: length(cell_obs_map) (%d) != length(y) (%d).",
                       {k + 1, (int)arms_out[k].cell_obs_map.size(), N_k});
        }
    }
    // Second pass: REs come after all betas.
    for (int k = 0; k < n_arms; k++) {
        parsed_out[k].re_start = n_x_running;
        n_x_running += parsed_out[k].n_re_groups;
    }
    return n_x_running;
}

// The single-arm (ParsedArm, JointArm) pair every single-block kernel builds
// before handing off to the shared multi-block driver. Only the response, its
// trial counts and the obs -> unit map vary between kernels; the joint layout
// (beta at offset 0, the RE block right after it) and the RE precision
// tau_re = 1 / sigma_re^2 are the same in all of them.
//
// A backend with no per-observation unit map (the HSGP dense basis) passes a
// length-N vector of zeros for `spatial_idx`, which the parsed arm carries but
// never indexes.
//
// `offset_nullable` is the optional per-observation offset added to eta ahead of
// the linear predictor. The generic driver reads it off ParsedArm::offset, so
// wiring it here covers every kernel that builds its arm through this helper.
//
// `weights_nullable` is the optional per-observation likelihood weight, carried
// on JointArm::weights into the arm's BuiltinFamilyResponse, which scales the
// log-density, the score and the Fisher curvature by the same w_i.
void make_single_arm(
    std::vector<ParsedArm>& parsed,
    std::vector<JointArm>& arms,
    const Rcpp::NumericMatrix& X,
    const Rcpp::NumericVector& re_idx,
    const Rcpp::IntegerVector& spatial_idx,
    int p, int n_re_groups, double sigma_re,
    const Rcpp::NumericVector& y,
    const Rcpp::IntegerVector& n_trials,
    const std::string& family, double phi, int N,
    Rcpp::Nullable<Rcpp::NumericVector> offset_nullable = R_NilValue,
    Rcpp::Nullable<Rcpp::NumericVector> weights_nullable = R_NilValue
);

// Per-arm Gaussian beta + RE priors. Identical across all backends.
// `tau_beta` is the weak default precision applied to any arm carrying no
// per-coefficient `beta_prior_prec` (DEFAULT_TAU_BETA, the engine default).
// `add_diag(i, prec)` is the only thing that separates the dense Hessian sink
// from the sparse one, so one body serves both.
template<typename AddDiag>
inline void add_per_arm_beta_re_priors_impl(
    DenseVec& grad,
    const Rcpp::NumericVector& x,
    const std::vector<ParsedArm>& parsed,
    double tau_beta,
    AddDiag add_diag
) {
    for (const ParsedArm& pa : parsed) {
        const bool has_prior = ((int)pa.beta_prior_prec.size() == pa.p);
        for (int j = 0; j < pa.p; j++) {
            const int idx = pa.beta_start + j;
            const double prec = has_prior ? pa.beta_prior_prec[j] : tau_beta;
            const double mean = ((int)pa.beta_prior_mean.size() == pa.p)
                                ? pa.beta_prior_mean[j] : 0.0;
            grad[idx] -= prec * (x[idx] - mean);
            add_diag(idx, prec);
        }
        for (int g = 0; g < pa.n_re_groups; g++) {
            const int idx = pa.re_start + g;
            grad[idx] -= pa.tau_re * x[idx];
            add_diag(idx, pa.tau_re);
        }
    }
}

inline void add_per_arm_beta_re_priors(
    DenseVec& grad, DenseMat& H,
    const Rcpp::NumericVector& x,
    const std::vector<ParsedArm>& parsed,
    double tau_beta = DEFAULT_TAU_BETA
) {
    add_per_arm_beta_re_priors_impl(
        grad, x, parsed, tau_beta,
        [&H](int i, double prec) { H[i][i] += prec; });
}

// Sparse twin of add_per_arm_beta_re_priors. Writes diagonal entries via
// SparseHessianBuilder::add.
inline void add_per_arm_beta_re_priors_sparse(
    DenseVec& grad, SparseHessianBuilder& H,
    const Rcpp::NumericVector& x,
    const std::vector<ParsedArm>& parsed,
    double tau_beta = DEFAULT_TAU_BETA
) {
    add_per_arm_beta_re_priors_impl(
        grad, x, parsed, tau_beta,
        [&H](int i, double prec) { H.add(i, i, prec); });
}

// Per-arm RE + beta log-prior contribution.
//
// EVERY term add_per_arm_beta_re_priors writes into the gradient and Hessian is
// written here too, at the same precisions. The weak default beta prior
// (tau_beta) used to be dropped, on the ground that a joint log-marginal should
// stay comparable to two single-arm fits -- but the single-arm spec path
// (laplace_spec.cpp) INCLUDES it, so the two entry families reported
// `log_marginal` on two conventions and a compare_models() or logLik() across
// them was reading a constant offset as evidence (gcol33/tulpa#698). It also
// left the joint objective missing a term its own gradient applies, which is
// the exact failure the informative-prior note below describes.
//
// An INFORMATIVE per-arm beta prior (beta_prior_prec set by the consumer) was
// already included, and for the same reason: it must enter the penalized
// objective so the inner Newton's line search accepts the prior-driven steps
// add_per_arm_beta_re_priors writes into the gradient. Without this the gradient
// pulls beta toward the prior mean while the objective (likelihood only)
// rejects the step, pinning beta at the unpenalized MLE -- which at the
// occupancy psi-p boundary runs to +Inf (occu_cover coupling).
//
// The mode does not move: the gradient and Hessian already carried this term.
// The reported `log_marginal` does, by the density and normalizer of the weak
// prior at the mode, and softmax cell weights within a fit are unchanged
// because the shift is common to every cell.
inline double log_prior_per_arm_re(const Rcpp::NumericVector& x,
                                    const std::vector<ParsedArm>& parsed,
                                    double tau_beta = DEFAULT_TAU_BETA) {
    constexpr double LOG_2PI = 1.8378770664093454835606594728112;
    double lp = 0.0;
    for (const ParsedArm& pa : parsed) {
        for (int g = 0; g < pa.n_re_groups; g++) {
            double v = x[pa.re_start + g];
            lp -= 0.5 * pa.tau_re * v * v;
        }
        if (pa.n_re_groups > 0) {
            lp += 0.5 * pa.n_re_groups * (std::log(pa.tau_re) - LOG_2PI);
        }
        // Mirrors add_per_arm_beta_re_priors_impl's own choice of precision:
        // the consumer's per-coefficient prior where it supplied one, the weak
        // default otherwise.
        const bool has_prior = ((int)pa.beta_prior_prec.size() == pa.p);
        for (int j = 0; j < pa.p; j++) {
            const double prec = has_prior ? pa.beta_prior_prec[j] : tau_beta;
            // tau = 0 (sd = Inf) is a flat improper prior: no density and no
            // normalizer, and 0.5*log(0) would poison both the log-marginal and
            // the line-search objective.
            if (prec == 0.0) continue;
            const double mean = ((int)pa.beta_prior_mean.size() == pa.p)
                                ? pa.beta_prior_mean[j] : 0.0;
            const double d = x[pa.beta_start + j] - mean;
            lp -= 0.5 * prec * d * d;
            lp += 0.5 * (std::log(prec) - LOG_2PI);
        }
    }
    return lp;
}

// Per-arm values that vary over the outer grid beyond the latent-block axes: an
// arm's dispersion crossed onto the grid as its own axis. Entry k is empty when
// arm k carries no such axis, else n_grid * n_cols values laid cell-major, cell
// kg and column s at kg * n_cols + s. One column is one fitted response: the
// single-species driver reads one, the batched driver one per species, so each
// species' axis sits at its own nodes over the cell layout the batch shares.
struct ArmGridTable {
    int n_grid = 0;
    int n_cols = 1;
    std::vector<std::vector<double>> values;

    bool active(int k) const {
        return k < static_cast<int>(values.size()) && !values[k].empty();
    }

    bool any() const {
        for (const auto& v : values) if (!v.empty()) return true;
        return false;
    }

    // Arm k's n_cols values at cell kg, written to dst[0], ..., dst[n_cols - 1].
    void load_cell(int k, int kg, double* dst) const {
        const double* row = values[k].data() + static_cast<std::size_t>(kg) * n_cols;
        for (int s = 0; s < n_cols; s++) dst[s] = row[s];
    }
};

// Parse an optional per-arm list into an ArmGridTable. Entry k is NULL or
// length 0 (no axis), a length-n_grid vector when n_cols == 1, or an
// [n_grid x n_cols] matrix (rows are outer-grid cells, columns responses).
inline ArmGridTable parse_arm_grid_table(
    Rcpp::Nullable<Rcpp::List> per_arm, int n_arms, int n_grid, int n_cols,
    const char* arg_name
) {
    ArmGridTable out;
    out.n_grid = n_grid;
    out.n_cols = n_cols;
    out.values.assign(n_arms, std::vector<double>());
    if (per_arm.isNull()) return out;
    Rcpp::List lst(per_arm);
    if (static_cast<int>(lst.size()) != n_arms) {
        tulpa::stop("%s must have length n_arms (%d).", {arg_name, n_arms});
    }
    for (int k = 0; k < n_arms; k++) {
        if (Rf_isNull(lst[k])) continue;
        Rcpp::NumericVector v = Rcpp::as<Rcpp::NumericVector>(lst[k]);
        if (v.size() == 0) continue;
        const bool dims_ok = v.hasAttribute("dim")
            ? (Rf_nrows(v) == n_grid && Rf_ncols(v) == n_cols)
            : (n_cols == 1 && static_cast<int>(v.size()) == n_grid);
        if (!dims_ok) {
            tulpa::stop("%s[[%d]] must have length 0 or be [n_grid x %d] with "
                       "n_grid = %d (the flat outer-grid size).",
                       {arg_name, k + 1, n_cols, n_grid});
        }
        std::vector<double>& dst = out.values[k];
        dst.resize(static_cast<std::size_t>(n_grid) * n_cols);
        for (int s = 0; s < n_cols; s++)
            for (int kg = 0; kg < n_grid; kg++)
                dst[static_cast<std::size_t>(kg) * n_cols + s] =
                    v[static_cast<std::size_t>(s) * n_grid + kg];
    }
    return out;
}

} // namespace tulpa

#endif // TULPA_NESTED_LAPLACE_JOINT_CORE_H
