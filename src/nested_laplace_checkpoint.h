// nested_laplace_checkpoint.h
// Grid-cell checkpoint/resume for the nested-Laplace outer grid.
//
// The outer grid is the natural checkpoint boundary: each cell over the
// hyperparameter coordinate is independent and produces a self-contained
// LaplaceResult. A killed or interrupted fit can resume from the last completed
// cell instead of restarting, which matters for EVA-scale fits that run for
// hours. The on-disk format, load/append/torn-tail logic, fingerprinting, and
// per-cell key construction are generic and live in checkpoint_io.h; this file
// is the LaplaceResult specialization (GridCheckpoint) plus the single-arm
// kernel checkpoint factory.
//
// Keying is by the cell's hyperparameter coordinate (the theta-grid row plus any
// per-arm phi value), not the integer index, so an adaptive-grid refinement pass
// that appends newly spawned cells stores them under their own keys and a resume
// hits every previously completed cell regardless of visit order. "Fresh vs
// resume" is decided by the R front door (it removes the file before the first
// kernel call when resume = FALSE); at this layer a present, matching file is
// always loaded, so the several kernel calls within one fit share it.

#ifndef TULPA_NESTED_LAPLACE_CHECKPOINT_H
#define TULPA_NESTED_LAPLACE_CHECKPOINT_H

#include "checkpoint_io.h"
#include "laplace_core.h"
#include "laplace_re_priors.h"
#include <memory>
#include <string>
#include <vector>

namespace tulpa {

// LaplaceResult payload (de)serialization -- the customization points the
// generic CheckpointLog finds by ADL. Every field a resumed cell must reproduce
// bit-for-bit is written, so a loaded cell is indistinguishable from a freshly
// solved one. That means EVERY field, not the eleven the grid merge loop reads
// first: a cell resumed without its skew / importance / debias / CILA payload
// comes back looking like a cell that never computed them, and the grid then
// mixes corrected fresh cells with uncorrected resumed ones. Adding a field to
// LaplaceResult means adding it here, in the same order on both sides, and
// bumping CheckpointLog::MAGIC.
inline std::string ckpt_serialize(const LaplaceResult& r) {
    std::string buf;
    ckpt_put(buf, r.log_marginal);
    ckpt_put(buf, r.log_det_Q);
    ckpt_put<std::int32_t>(buf, r.n_iter);
    ckpt_put<std::uint8_t>(buf, r.converged ? 1u : 0u);
    ckpt_put(buf, r.score_max);
    ckpt_put<std::uint8_t>(buf, r.hessian_pd_at_mode ? 1u : 0u);
    ckpt_put<std::uint8_t>(buf, r.pd_conditioned ? 1u : 0u);
    ckpt_put<std::uint8_t>(buf, r.start_infeasible ? 1u : 0u);
    ckpt_put<std::uint8_t>(buf, r.s2z_log_det_fallback ? 1u : 0u);
    ckpt_put<std::uint8_t>(buf, r.s2z_field_indefinite ? 1u : 0u);
    ckpt_put<std::uint8_t>(buf, r.device_cpu_recovered ? 1u : 0u);
    ckpt_put_span(buf, r.mode);
    ckpt_put<std::int32_t>(buf, r.Q_csc_n);
    ckpt_put_span(buf, r.Q_csc_p);
    ckpt_put_span(buf, r.Q_csc_i);
    ckpt_put_span(buf, r.Q_csc_x);
    ckpt_put_span(buf, r.Q_soft_ptr);
    ckpt_put_span(buf, r.Q_soft_idx);
    ckpt_put_span(buf, r.Q_soft_D);
    ckpt_put_span(buf, r.re_cov_flat);
    ckpt_put_span(buf, r.re_cov_block_sizes);
    ckpt_put_span(buf, r.eta_var);
    ckpt_put_span(buf, r.eta_mean);
    ckpt_put_span(buf, r.eta_shift);
    // Inner-Laplace skewness + location term
    ckpt_put_span(buf, r.inner_skew);
    ckpt_put_span(buf, r.inner_skew_gamma1);
    ckpt_put_str(buf, r.inner_skew_gamma1_declined);
    ckpt_put_span(buf, r.inner_skew_idx);
    ckpt_put<std::int32_t>(buf, r.inner_skew_dropped);
    ckpt_put_str(buf, r.inner_skew_declined);
    ckpt_put_span(buf, r.inner_skew_arms_declined);
    // Leading-order mean shift
    ckpt_put_span(buf, r.inner_mean_shift);
    ckpt_put_str(buf, r.inner_mean_shift_declined);
    // Inner-Laplace importance curve
    ckpt_put_span(buf, r.inner_is_z);
    ckpt_put_span(buf, r.inner_is_log_joint);
    ckpt_put_span(buf, r.inner_is_sigma);
    ckpt_put_str(buf, r.inner_is_declined);
    // Subspace debias
    ckpt_put_span(buf, r.debias_idx);
    ckpt_put_span(buf, r.debias_draws);
    ckpt_put_span(buf, r.debias_sigma_ss);
    ckpt_put<std::int32_t>(buf, r.debias_n_kept);
    ckpt_put(buf, r.debias_accept);
    ckpt_put(buf, r.debias_scale);
    ckpt_put_str(buf, r.debias_declined);
    ckpt_put_span(buf, r.debias_importance);
    ckpt_put_span(buf, r.debias_importance_log_weights);
    // Corrected integrated Laplace
    ckpt_put<std::uint8_t>(buf, r.cila_requested ? 1u : 0u);
    ckpt_put_span(buf, r.cila_log_w);
    ckpt_put_span(buf, r.cila_fixed);
    ckpt_put(buf, r.cila_log_marginal);
    ckpt_put<std::int32_t>(buf, r.cila_n_points);
    ckpt_put<std::int32_t>(buf, r.cila_n_fixed);
    ckpt_put<std::int32_t>(buf, r.cila_variant);
    ckpt_put_str(buf, r.cila_declined);
    ckpt_put_str(buf, r.cila_fallback);
    return buf;
}

inline bool ckpt_deserialize(CkptReader& rd, LaplaceResult& r) {
    r.log_marginal       = rd.get<double>();
    r.log_det_Q          = rd.get<double>();
    r.n_iter             = rd.get<std::int32_t>();
    r.converged          = (rd.get<std::uint8_t>() != 0);
    r.score_max          = rd.get<double>();
    r.hessian_pd_at_mode = (rd.get<std::uint8_t>() != 0);
    r.pd_conditioned     = (rd.get<std::uint8_t>() != 0);
    r.start_infeasible   = (rd.get<std::uint8_t>() != 0);
    r.s2z_log_det_fallback = (rd.get<std::uint8_t>() != 0);
    r.s2z_field_indefinite = (rd.get<std::uint8_t>() != 0);
    r.device_cpu_recovered = (rd.get<std::uint8_t>() != 0);
    r.mode               = rd.get_span<double>();
    r.Q_csc_n            = rd.get<std::int32_t>();
    r.Q_csc_p            = rd.get_span<int>();
    r.Q_csc_i            = rd.get_span<int>();
    r.Q_csc_x            = rd.get_span<double>();
    r.Q_soft_ptr         = rd.get_span<int>();
    r.Q_soft_idx         = rd.get_span<int>();
    r.Q_soft_D           = rd.get_span<double>();
    r.re_cov_flat        = rd.get_span<double>();
    r.re_cov_block_sizes = rd.get_span<int>();
    r.eta_var            = rd.get_span<double>();
    r.eta_mean           = rd.get_span<double>();
    r.eta_shift          = rd.get_span<double>();
    r.inner_skew                 = rd.get_span<double>();
    r.inner_skew_gamma1          = rd.get_span<double>();
    r.inner_skew_gamma1_declined = rd.get_str();
    r.inner_skew_idx             = rd.get_span<int>();
    r.inner_skew_dropped         = rd.get<std::int32_t>();
    r.inner_skew_declined        = rd.get_str();
    r.inner_skew_arms_declined   = rd.get_span<int>();
    r.inner_mean_shift           = rd.get_span<double>();
    r.inner_mean_shift_declined  = rd.get_str();
    r.inner_is_z         = rd.get_span<double>();
    r.inner_is_log_joint = rd.get_span<double>();
    r.inner_is_sigma     = rd.get_span<double>();
    r.inner_is_declined  = rd.get_str();
    r.debias_idx         = rd.get_span<int>();
    r.debias_draws       = rd.get_span<double>();
    r.debias_sigma_ss    = rd.get_span<double>();
    r.debias_n_kept      = rd.get<std::int32_t>();
    r.debias_accept      = rd.get<double>();
    r.debias_scale       = rd.get<double>();
    r.debias_declined    = rd.get_str();
    r.debias_importance  = rd.get_span<double>();
    r.debias_importance_log_weights = rd.get_span<double>();
    r.cila_requested     = (rd.get<std::uint8_t>() != 0);
    r.cila_log_w         = rd.get_span<double>();
    r.cila_fixed         = rd.get_span<double>();
    r.cila_log_marginal  = rd.get<double>();
    r.cila_n_points      = rd.get<std::int32_t>();
    r.cila_n_fixed       = rd.get<std::int32_t>();
    r.cila_variant       = rd.get<std::int32_t>();
    r.cila_declined      = rd.get_str();
    r.cila_fallback      = rd.get_str();
    return rd.ok;
}

using GridCheckpoint = CheckpointLog<LaplaceResult>;

// The payload a call asks each cell to carry beyond its log-marginal and mode.
// The inputs fold into the fingerprint; the request goes into every cell's
// KEY, because the kernel calls of one fit share a checkpoint and differ in
// what they ask for. A record stored by a call that skipped the variance is
// then not read back as the cell of a call that wants it, which would report
// that cell as if it had none.
//
// Two parts of a request are optional payloads a solve adds without changing
// anything else in the cell -- the per-row predictive variance and the stored
// precision -- and are `flags`: a record carrying at least the requested ones
// serves the call, reduced to them (`nl_cell_fit_to_request()`). The inner
// skewness at the probed coordinates, the subspace debias and the corrected
// integrated Laplace move the cell's mean shift, draws or evidence, so they
// match exactly (`exact`).
enum : unsigned {
    NL_CELL_ETA_VAR = 1u,
    NL_CELL_STORE_Q = 2u,
    NL_CELL_N_FLAGS = 2u
};

struct NlCellRequest {
    std::string exact;
    unsigned    flags = 0u;
};

inline NlCellRequest nl_cell_request(
    bool eta_var, bool store_Q, bool compute_skew,
    const Rcpp::Nullable<Rcpp::IntegerVector>& skew_idx,
    const Rcpp::Nullable<Rcpp::List>& debias,
    const Rcpp::Nullable<Rcpp::List>& cila) {
    Fingerprint fp;
    fp.fold_pod(compute_skew);
    if (compute_skew) fold_sexp(fp, skew_idx.get());
    fold_sexp(fp, debias.get());
    fold_sexp(fp, cila.get());
    const std::uint64_t h = fp.value();
    NlCellRequest req;
    req.exact.assign(reinterpret_cast<const char*>(&h), sizeof(h));
    req.flags = (eta_var ? NL_CELL_ETA_VAR : 0u) | (store_Q ? NL_CELL_STORE_Q : 0u);
    return req;
}

// A cell record reduced to the optional payloads `flags` asks for: the fields
// a solve under the request leaves empty are emptied.
inline void nl_cell_fit_to_request(LaplaceResult& r, unsigned flags) {
    if (!(flags & NL_CELL_ETA_VAR)) r.eta_var.clear();
    if (!(flags & NL_CELL_STORE_Q)) {
        r.Q_csc_n = 0;
        r.Q_csc_p.clear();
        r.Q_csc_i.clear();
        r.Q_csc_x.clear();
        r.Q_soft_ptr.clear();
        r.Q_soft_idx.clear();
        r.Q_soft_D.clear();
    }
}

// The grid checkpoint of a call: `kb` holds the cells' coordinate keys, to
// which the request is appended (`CellKeyBuilder::take_candidates()`), and
// every record read back is reduced to the request.
inline std::unique_ptr<GridCheckpoint> nl_open_grid_checkpoint(
    const std::string& path, std::uint64_t fingerprint, CellKeyBuilder& kb,
    const NlCellRequest& req) {
    kb.add_tag(req.exact);
    const unsigned flags = req.flags;
    return std::unique_ptr<GridCheckpoint>(new GridCheckpoint(
        path, fingerprint, kb.take_candidates(flags, NL_CELL_N_FLAGS),
        [flags](LaplaceResult& r) { nl_cell_fit_to_request(r, flags); }));
}

// Build a checkpoint for a single-arm nested-Laplace grid entry (the
// NlEntryRun of nl_entry_inputs.h). `struct_seed` is a fingerprint of
// everything NOT visible here -- the kernel tag plus its latent structure (for
// the SPDE entry, the FEM operators, the projector and nu) -- folded by the
// caller; this helper then folds the shared observation inputs (y, X, re_idx,
// ...) and the grid's axis count on top. Keys are the per-cell coordinate over
// `grid_axes` (each a
// length-n_grid column; multi-axis grids are pre-expanded to n_grid R-side).
// Returns nullptr when `path` is empty, so a caller wires it unconditionally.
std::unique_ptr<GridCheckpoint> make_nl_grid_checkpoint(
    const std::string& path,
    std::uint64_t struct_seed,
    int max_iter, double tol,
    const Rcpp::NumericVector& y,
    const Rcpp::IntegerVector& n_trials,
    const Rcpp::NumericMatrix& X,
    const Rcpp::NumericVector& re_idx,
    int n_re_groups, double sigma_re,
    const std::string& family, double phi,
    // The fixed-effect prior moves every cell's mode. It is folded as the
    // per-coefficient mean and precision it resolves to, so the default and
    // the same prior written out share a fingerprint.
    const BetaPrior& beta_prior,
    const std::vector<Rcpp::NumericVector>& grid_axes,
    // nl_cell_request() of the call, appended to every key.
    const NlCellRequest& request,
    // Per-observation inputs a caller may or may not carry. Both move every
    // cell's mode and log-marginal, so two runs differing only in one of them
    // must not share a fingerprint.
    Rcpp::Nullable<Rcpp::NumericVector> offset = R_NilValue,
    Rcpp::Nullable<Rcpp::NumericVector> weights = R_NilValue);

// Running count, over the process, of outer-grid cells read back from a
// checkpoint instead of solved. One fit makes several kernel calls on one path
// (the first grid, a recentred refit, refinement rounds), so a door reports
// the difference of this count across its own run.
void nl_checkpoint_add_loaded(int n);
double nl_checkpoint_loaded_total();

} // namespace tulpa

#endif // TULPA_NESTED_LAPLACE_CHECKPOINT_H
