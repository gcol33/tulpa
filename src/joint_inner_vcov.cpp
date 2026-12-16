// joint_inner_vcov.cpp
// Per-cell constrained inner-covariance block extraction for the joint
// nested-Laplace post-grid step.
// See joint_inner_vcov.h.

#include "joint_inner_vcov.h"
#include "tulpa_stop.h"
#include "inv_block_extract.h"  // InvBlockConstraint, extract_inv_diag_blocks
#include "sparse_cholesky.h"
#include "omp_threads.h"
#include <Eigen/Core>
#include <Rcpp.h>
#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace tulpa {

namespace {

// Build an owned CHOLMOD lower-triangle symmetric sparse (stype = -1) from a
// CSC (Qp/Qi/Qx). Caller frees via M_cholmod_free_sparse on the same common.
cholmod_sparse* csc_to_cholmod(
    const int* Qp, const int* Qi, const double* Qx, int n_x, int nnz,
    cholmod_common* common
) {
    cholmod_sparse* A = M_cholmod_allocate_sparse(
        n_x, n_x, nnz, /*sorted=*/1, /*packed=*/1, /*stype=*/-1,
        CHOLMOD_REAL, common);
    if (!A) return nullptr;
    int* Ap = static_cast<int*>(A->p);
    int* Ai = static_cast<int*>(A->i);
    double* Ax = static_cast<double*>(A->x);
    for (int j = 0; j <= n_x; j++) Ap[j] = Qp[j];
    for (int e = 0; e < nnz; e++) { Ai[e] = Qi[e]; Ax[e] = Qx[e]; }
    return A;
}

int csc_lower_diag_slot(const int* Qp, const int* Qi, int j) {
    for (int e = Qp[j]; e < Qp[j + 1]; e++)
        if (Qi[e] == j) return e;
    return -1;
}

// Factorize Qk, retrying once with a tiny diagonal ridge if the bare precision
// is numerically singular (the field's constant direction can leave Qk singular;
// the sum-to-zero constraint projects that direction out, so the ridge's effect
// on the constrained block is negligible -- the same fallback the draw path
// uses). Leaves `solver` holding the factor on success.
bool factorize_cell(
    SparseCholeskySolver& solver,
    const int* Qp, const int* Qi, const double* Qx, int n_x, int nnz
) {
    solver.reset();
    cholmod_sparse* A = csc_to_cholmod(Qp, Qi, Qx, n_x, nnz, &solver.common());
    if (!A) return false;
    solver.analyze(A);
    bool ok = solver.factorize(A);
    M_cholmod_free_sparse(&A, &solver.common());
    if (ok) return true;

    // Bump stored diagonal entries by a relative jitter. An empty column or
    // one without a diagonal contributes no entry to the scale or the ridge.
    double diag_mean = 0.0;
    std::vector<int> diag_slots;
    for (int j = 0; j < n_x; j++) {
        const int e = csc_lower_diag_slot(Qp, Qi, j);
        if (e >= 0) { diag_mean += Qx[e]; diag_slots.push_back(e); }
    }
    const int n_diag = static_cast<int>(diag_slots.size());
    diag_mean = (n_diag > 0) ? diag_mean / n_diag : 0.0;
    const double jit = 1e-8 * (std::abs(diag_mean) + 1e-8);
    std::vector<double> Qx_r(Qx, Qx + nnz);
    for (int e : diag_slots) Qx_r[e] += jit;

    solver.reset();
    cholmod_sparse* A2 = csc_to_cholmod(Qp, Qi, Qx_r.data(), n_x, nnz,
                                        &solver.common());
    if (!A2) return false;
    solver.analyze(A2);
    ok = solver.factorize(A2);
    M_cholmod_free_sparse(&A2, &solver.common());
    return ok;
}

// Diagonal entry H_jj of a lower-triangle CSC, NaN where column j stores none.
double csc_lower_diag(const int* Qp, const int* Qi, const double* Qx, int j) {
    const int e = csc_lower_diag_slot(Qp, Qi, j);
    return e >= 0 ? Qx[e] : std::numeric_limits<double>::quiet_NaN();
}

// Anchor `constr` on the constraint rows and factorize the anchored
// precision H_a = H + E C E' it folds against (InvBlockConstraint), leaving
// `solver` holding that factor. With no rows, or no node that can carry an
// anchor, this is factorize_cell on H itself.
bool factorize_constrained_cell(
    SparseCholeskySolver& solver,
    const int* Qp, const int* Qi, const double* Qx, int n_x, int nnz,
    const std::vector<LinearConstraintRow>& groups,
    InvBlockConstraint& constr
) {
    constr.anchor(n_x, groups, [&](int j) {
        return csc_lower_diag(Qp, Qi, Qx, j);
    });
    if (constr.anchor_node.empty())
        return factorize_cell(solver, Qp, Qi, Qx, n_x, nnz);
    std::vector<double> Qx_a(Qx, Qx + nnz);
    for (std::size_t a = 0; a < constr.anchor_node.size(); a++) {
        const int j = constr.anchor_node[a];
        for (int e = Qp[j]; e < Qp[j + 1]; e++)
            if (Qi[e] == j) { Qx_a[e] += constr.anchor_weight[a]; break; }
    }
    return factorize_cell(solver, Qp, Qi, Qx_a.data(), n_x, nnz);
}

} // namespace

bool fold_cell_constraint(
    SparseCholeskySolver& solver,
    const int* Qp, const int* Qi, const double* Qx, int n_x, int nnz,
    const CellConstraintRows& cons, InvBlockConstraint& constr,
    const char** why
) {
    const char* unused = "";
    const char** w = why ? why : &unused;
    // The soft rows lead, with D^{-1} on their block of the capacitance and
    // zero (the hard limit) on the rest.
    const int ns = static_cast<int>(cons.soft.size());
    std::vector<LinearConstraintRow> rows = cons.soft;
    rows.insert(rows.end(), cons.hard.begin(), cons.hard.end());
    const int kc = static_cast<int>(rows.size());
    std::vector<double> Dinv;
    if (ns > 0) {
        if (cons.soft_D.size() != static_cast<std::size_t>(ns) * ns) {
            *w = "the soft rows' precision is not a square matrix of their count";
            return false;
        }
        SmallChol cd;
        cd.factor(cons.soft_D, ns);
        if (!cd.ok) {
            *w = "the soft rows' precision is not positive definite";
            return false;
        }
        Dinv.assign(static_cast<std::size_t>(kc) * kc, 0.0);
        std::vector<double> e(ns), col(ns);
        for (int j = 0; j < ns; j++) {
            std::fill(e.begin(), e.end(), 0.0);
            e[j] = 1.0;
            cd.solve(e.data(), col.data());
            for (int i = 0; i < ns; i++)
                Dinv[static_cast<std::size_t>(i) * kc + j] = col[i];
        }
    }
    if (!factorize_constrained_cell(solver, Qp, Qi, Qx, n_x, nnz, rows, constr)) {
        *w = "the cell precision does not factor";
        return false;
    }
    if (rows.empty()) return true;
    constr.build([&](const double* rhs, double* o, int ncol) {
                     solver.solve(rhs, o, n_x, ncol);
                 }, n_x, ns > 0 ? &Dinv : nullptr);
    return true;
}

namespace {

// Visit every entry of one cell's constrained block the extraction computes,
// as emit(a, b, value) with a >= b (positions into idx0). That is the whole
// lower triangle, less the field x field off-diagonal under field_marginal,
// which is never formed. Writing the block out and accumulating a grid mixture
// are two sinks on this one assembly.
template <class Emit>
bool visit_inner_vcov_cell(
    const int* Qp, const int* Qi, const double* Qx, int n_x, int nnz,
    const std::vector<int>& idx0, int n_dense,
    const CellConstraintRows& cons,
    bool field_marginal,
    SparseCholeskySolver& solver,
    Emit&& emit
) {
    const int p = static_cast<int>(idx0.size());
    if (p == 0) return true;
    if (n_dense < 0) n_dense = 0;
    if (n_dense > p) n_dense = p;
    const int n_field = p - n_dense;

    // The fold W = C Vb (one column per constraint row and per anchor) and its
    // factored capacitance, shared through inv_block_extract.h with the
    // Newton-loop extraction and laplace_newton.h's diagonal-block path, so
    // the conditioning-by-kriging algebra is written once.
    InvBlockConstraint constr;
    if (!fold_cell_constraint(solver, Qp, Qi, Qx, n_x, nnz, cons, constr))
        return false;

    // Columns of C = Qk^{-1} to solve (of the anchored Qk under a constraint):
    // the dense (fixed-effect) block in the cheap recipe; every idx column in
    // full mode. The columns reach the factor in one multi-column solve, the
    // call extract_inv_diag_blocks() makes for the same unit columns, so the
    // Newton-loop extraction of a leading block reads the same numbers.
    const int n_solve = field_marginal ? n_dense : p;
    std::vector<std::vector<double>> C_cols(n_solve);
    if (n_solve > 0) {
        const std::size_t n = static_cast<std::size_t>(n_x);
        std::vector<double> E(n * n_solve, 0.0), V(n * n_solve, 0.0);
        for (int t = 0; t < n_solve; t++) E[n * t + idx0[t]] = 1.0;
        solver.solve(E.data(), V.data(), n_x, n_solve);
        for (int t = 0; t < n_solve; t++)
            C_cols[t].assign(V.begin() + n * t, V.begin() + n * (t + 1));
    }

    // Field marginal variances via one Takahashi selected-inversion pass (only
    // needed in the cheap recipe; full mode reads field diagonals off C_cols).
    std::vector<double> diag_inv;
    if (field_marginal && n_field > 0) {
        diag_inv = solver.selected_inversion_diagonal();   // length n_x, orig order
        if (static_cast<int>(diag_inv.size()) != n_x) return false;
    }

    // Constraint correction corr(a,b) = G_a' Cap^{-1} G_b, G_a = W[idx0[a], :].
    // Precompute y_a = Cap^{-1} G_a for every idx position touched.
    std::vector<std::vector<double>> yvec;
    if (constr.usable) {
        yvec.resize(p);
        for (int a = 0; a < p; a++) constr.solve_y(idx0[a], yvec[a]);
    }
    const bool have_corr = constr.usable;

    // Assemble the constrained block (lower triangle + mirror). field x field
    // off-diagonal in the cheap recipe stays 0.
    for (int a = 0; a < p; a++) {
        for (int b = 0; b <= a; b++) {
            const bool both_field = (a >= n_dense) && (b >= n_dense);
            double cval;
            if (field_marginal && both_field) {
                if (a == b) cval = diag_inv[idx0[a]];
                else continue;   // off-diagonal field x field: leave 0
            } else {
                // Unconstrained C[idx0[a], idx0[b]] from a solved column. `b` is
                // always solved here: without field_marginal every idx column is
                // solved, and with it this arm is reached only when b < n_dense,
                // since b <= a and both_field is false.
                cval = C_cols[b][idx0[a]];
            }
            const double corr =
                have_corr ? constr.correction(idx0[a], yvec[b]) : 0.0;
            emit(a, b, cval - corr);
        }
    }
    return true;
}

} // namespace

bool extract_inner_vcov_block_cell(
    const int* Qp, const int* Qi, const double* Qx, int n_x, int nnz,
    const std::vector<int>& idx0, int n_dense,
    const CellConstraintRows& cons,
    bool field_marginal,
    SparseCholeskySolver& solver,
    std::vector<double>& out_block
) {
    const std::size_t p = idx0.size();
    out_block.assign(p * p, 0.0);
    return visit_inner_vcov_cell(
        Qp, Qi, Qx, n_x, nnz, idx0, n_dense, cons, field_marginal, solver,
        [&](int a, int b, double val) {
            out_block[static_cast<std::size_t>(a) + static_cast<std::size_t>(b) * p] = val;
            out_block[static_cast<std::size_t>(b) + static_cast<std::size_t>(a) * p] = val;
        });
}

bool extract_inner_vcov_strip_cell(
    const int* Qp, const int* Qi, const double* Qx, int n_x, int nnz,
    const std::vector<int>& idx0, int n_dense,
    const CellConstraintRows& cons,
    bool field_marginal,
    SparseCholeskySolver& solver,
    InnerVcovStrip& out
) {
    const int p = static_cast<int>(idx0.size());
    const int s = inner_vcov_strip_width(p, n_dense, field_marginal);
    out.p = p;
    out.s = s;
    out.strip.assign(static_cast<std::size_t>(p) * s, 0.0);
    out.diag.assign(static_cast<std::size_t>(p - s), 0.0);
    return visit_inner_vcov_cell(
        Qp, Qi, Qx, n_x, nnz, idx0, n_dense, cons, field_marginal, solver,
        [&](int a, int b, double val) {
            if (b < s)
                out.strip[static_cast<std::size_t>(a) + static_cast<std::size_t>(b) * p] = val;
            else
                out.diag[static_cast<std::size_t>(a - s)] = val;
        });
}

bool extract_joint_fixed_block(
    const int* Qp, const int* Qi, const double* Qx, int n_x, int nnz,
    const JointFixedBlockRequest& req,
    const CellConstraintRows& cons,
    SparseCholeskySolver& solver,
    std::vector<double>& flat_out,
    std::vector<int>& sizes_out
) {
    const int p = req.p;
    if (p <= 0 || p > n_x || nnz <= 0) return false;
    if (!req.extra_idx.empty()) {
        std::vector<int> idx0(static_cast<std::size_t>(p));
        for (int j = 0; j < p; j++) idx0[static_cast<std::size_t>(j)] = j;
        for (int e : req.extra_idx) {
            if (e < p || e >= n_x) return false;
            idx0.push_back(e);
        }
        std::vector<double> block;
        if (!extract_inner_vcov_block_cell(
                Qp, Qi, Qx, n_x, nnz, idx0, static_cast<int>(idx0.size()),
                cons, /*field_marginal=*/false, solver, block)) {
            return false;
        }
        flat_out.insert(flat_out.end(), block.begin(), block.end());
        sizes_out.push_back(static_cast<int>(idx0.size()));
        return true;
    }
    InvBlockConstraint constr;
    if (!fold_cell_constraint(solver, Qp, Qi, Qx, n_x, nnz, cons, constr))
        return false;
    auto solve_cell = [&](const double* rhs, double* out, int ncol) {
        solver.solve(rhs, out, n_x, ncol);
    };

    const std::size_t before = sizes_out.size();
    // MirrorLower + the leading (0, p) range reproduce
    // extract_inner_vcov_block_cell's own assembly for idx = [0, p),
    // n_dense = p, field_marginal = false, entry for entry.
    extract_inv_diag_blocks(solve_cell, n_x,
                            std::vector<std::pair<int, int>>{{0, p}},
                            &constr, InvBlockSymmetry::MirrorLower,
                            flat_out, sizes_out);
    return sizes_out.size() > before;
}

bool extract_joint_eta_var(
    const int* Qp, const int* Qi, const double* Qx, int n_x, int nnz,
    const RowLoadings& L,
    const CellConstraintRows& cons,
    SparseCholeskySolver& solver,
    std::vector<double>& var_out,
    const JointShiftRhs* shift_rhs,
    std::vector<double>* shift_out
) {
    if (shift_out) shift_out->clear();
    const int N = L.n_rows();
    const double failed = std::numeric_limits<double>::quiet_NaN();
    var_out.assign(N > 0 ? static_cast<std::size_t>(N) : 0, failed);
    if (N <= 0 || n_x <= 0 || nnz <= 0) return false;
    InvBlockConstraint pins;
    if (!fold_cell_constraint(solver, Qp, Qi, Qx, n_x, nnz, cons, pins))
        return false;
    // A fold whose capacitance does not factor would leave the variance of
    // the unconditioned, unpinned precision, which is not the approximation's.
    if (!cons.empty() && !pins.usable) return false;

    const RowClasses classes = row_classes_from_loadings(L);
    std::vector<double> a(n_x, 0.0), z(n_x, 0.0);
    std::vector<double> class_var(classes.size(), failed);
    // a' H_a^-1 a reads the entries of H_a^-1 at the pairs of a row's loading.
    // A row's coordinates load the same observation, so the data term couples
    // them and every pair lies on the precision's pattern, which the one
    // Takahashi selected inversion of the cell's factor holds: one pass costs
    // about one factorization, where a solve per distinct row costs one pass
    // over the factor each: 640 of them on an 8 x 8 x 10 space-time
    // interaction, 72% of its cells' solve time. A row with a pair off the
    // computed pattern (a loading the data term does not couple) is solved.
    const SparseCholeskySolver::SelectedInverse si =
        classes.size() > 1 ? solver.selected_inversion_full()
                           : SparseCholeskySolver::SelectedInverse();
    std::vector<std::pair<int, double>> qf_work;
    for (std::size_t c = 0; c < classes.size(); c++) {
        const int r = classes.class_rep[c];
        const std::size_t first = L.off[r], last = L.off[r + 1];
        double vq = 0.0;
        const bool on_pattern = si.n == n_x &&
            si.quad_form(L.idx.data() + first, L.w.data() + first,
                         last - first, &vq, qf_work);
        if (on_pattern) {
            vq -= pins.quad_correction(L.idx.data(), L.w.data(), first, last);
            class_var[c] = (std::isfinite(vq) && vq >= 0.0) ? vq : failed;
            continue;
        }
        for (std::size_t e = first; e < last; e++) a[L.idx[e]] += L.w[e];
        const bool ok = solver.solve(a.data(), z.data(), n_x);
        double v = 0.0;
        if (ok) {
            // a is sparse, so a' z reads z only where a is nonzero. A repeated
            // index was accumulated into one entry of `a`, so it is read once.
            for (std::size_t e = first; e < last; e++) {
                const int j = L.idx[e];
                if (a[j] != 0.0) { v += a[j] * z[j]; a[j] = 0.0; }
            }
            v -= pins.quad_correction(L.idx.data(), L.w.data(), first, last);
        }
        for (std::size_t e = first; e < last; e++) a[L.idx[e]] = 0.0;
        // Sigma is positive definite, so a' Sigma a is negative only when the
        // solve lost accuracy; a zero there would give an interval zero width.
        class_var[c] = (ok && std::isfinite(v) && v >= 0.0) ? v : failed;
    }
    for (int r = 0; r < N; r++) var_out[r] = class_var[classes.row_class[r]];

    if (shift_rhs && shift_out) {
        std::vector<double> g;
        if ((*shift_rhs)(var_out, g) && static_cast<int>(g.size()) == n_x) {
            // Sigma g = H_a^-1 g less the fold's correction (apply()), the
            // conditioning-by-kriging the variances above subtract per row.
            std::vector<double> ainv_g(n_x, 0.0), sg(n_x, 0.0);
            if (solver.solve(g.data(), ainv_g.data(), n_x)) {
                pins.apply(g.data(), ainv_g.data(), sg.data(), n_x);
                bool finite = true;
                for (double v : sg) if (!std::isfinite(v)) { finite = false; break; }
                if (finite) *shift_out = std::move(sg);
            }
        }
    }
    return true;
}

bool draw_constrained_cell(
    const int* Qp, const int* Qi, const double* Qx, int n_x, int nnz,
    const CellConstraintRows& cons,
    const double* eps, int n_draws,
    SparseCholeskySolver& solver,
    std::vector<double>& out, const char** why
) {
    out.assign(static_cast<std::size_t>(n_x) * n_draws, 0.0);
    InvBlockConstraint constr;
    if (!fold_cell_constraint(solver, Qp, Qi, Qx, n_x, nnz, cons, constr, why))
        return false;
    // z = P' L^{-T} eps: a draw with precision H_a, the anchored Q.
    if (n_draws > 0 &&
        !solver.apply_inv_chol_factor(eps, out.data(), n_x, n_draws)) {
        *why = "the cell factor has no LL' square root";
        return false;
    }
    if (cons.empty()) return true;
    if (!constr.usable) {
        *why = "the cell precision is not positive definite on the constraint set";
        return false;
    }
    const InvBlockConstraint::DrawTransform T = constr.draw_transform();
    if (!T.ok) {
        *why = "the cell precision is indefinite off the constraint set";
        return false;
    }
    for (int c = 0; c < n_draws; c++)
        constr.condition_draw(out.data() + static_cast<std::size_t>(c) * n_x,
                              n_x, T);
    return true;
}

} // namespace tulpa

namespace {

// The R-supplied inputs both grid entries read, checked and copied to POD
// before any parallel region opens (the R API is not thread-safe).
struct VcovGridInputs {
    int n_grid = 0;
    int p = 0;
    std::vector<int> idx0;
    std::vector<tulpa::CellConstraintRows> cons;   // per cell
    std::vector<std::vector<int>> Qp, Qi;
    std::vector<std::vector<double>> Qx;
    std::vector<char> has_cell;
    int nnz(int k) const { return static_cast<int>(Qx[k].size()); }
};

// Every R-supplied index is checked here: an index outside [1, n_x] is an
// out-of-bounds WRITE into an n_x-sized solve buffer, and inside an OpenMP team
// that corrupts a sibling thread's arena rather than faulting. A NULL, empty or
// malformed cell is marked absent rather than refused: CHOLMOD and the ridge
// fallback both index Qi / Qx off the pointer array, so a malformed cell would
// read outside the extraction rather than fail to factor.
//
// The constraint of cell k (tulpa::CellConstraintRows) is the hard rows
// `A_cols_list`, shared by every cell, and the soft rows `soft_cols_list`
// with that cell's precision `soft_D_per_grid[[k]]` (a k x k matrix; NULL for a
// cell whose stored precision already holds every pin). The soft rows are read
// only where a cell carries a precision for them.
VcovGridInputs read_vcov_grid_inputs(
    Rcpp::List Q_p_per_grid, Rcpp::List Q_i_per_grid, Rcpp::List Q_x_per_grid,
    int n_x, Rcpp::IntegerVector idx, Rcpp::List A_cols_list,
    Rcpp::Nullable<Rcpp::List> soft_cols_list = R_NilValue,
    Rcpp::Nullable<Rcpp::List> soft_D_per_grid = R_NilValue
) {
    VcovGridInputs in;
    in.n_grid = Q_p_per_grid.size();
    in.p = idx.size();
    const int n_grid = in.n_grid, p = in.p;

    if (n_x <= 0)
        tulpa::stop("n_x (%d) must be positive.", {n_x});
    if (Q_i_per_grid.size() != (R_xlen_t)n_grid ||
        Q_x_per_grid.size() != (R_xlen_t)n_grid)
        tulpa::stop("Q_p_per_grid, Q_i_per_grid and Q_x_per_grid must have the "
                   "same length.");
    if (p > n_x)
        tulpa::stop("idx holds %d indices, more than the %d latent coordinates.",
                   {p, n_x});

    in.idx0.resize(p);
    for (int t = 0; t < p; t++) {
        const int v = idx[t];
        if (v == NA_INTEGER || v < 1 || v > n_x)
            tulpa::stop("idx[%d] is not a latent index in [1, %d].", {t + 1, n_x});
        in.idx0[t] = v - 1;
    }
    const std::vector<tulpa::LinearConstraintRow> hard =
        tulpa::read_constraint_rows(A_cols_list, n_x, "A_cols_list");
    const std::vector<tulpa::LinearConstraintRow> soft =
        soft_cols_list.isNotNull()
            ? tulpa::read_constraint_rows(Rcpp::List(soft_cols_list), n_x,
                                          "soft_cols_list")
            : std::vector<tulpa::LinearConstraintRow>();
    const int ns = static_cast<int>(soft.size());
    Rcpp::List soft_D;
    if (soft_D_per_grid.isNotNull()) {
        soft_D = Rcpp::List(soft_D_per_grid);
        if (soft_D.size() != (R_xlen_t)n_grid)
            tulpa::stop("soft_D_per_grid has %d entries, the grid has %d cells.",
                       {(int)soft_D.size(), n_grid});
    }
    in.cons.resize(n_grid);
    for (int k = 0; k < n_grid; k++) {
        tulpa::CellConstraintRows& c = in.cons[k];
        c.hard = hard;
        if (ns == 0 || soft_D.size() == 0 || Rf_isNull(soft_D[k])) continue;
        Rcpp::NumericMatrix Dk(soft_D[k]);
        if (Dk.nrow() != ns || Dk.ncol() != ns)
            tulpa::stop("soft_D_per_grid[[%d]] is not %d x %d.", {k + 1, ns, ns});
        c.soft = soft;
        c.soft_D.resize(static_cast<std::size_t>(ns) * ns);
        for (int i = 0; i < ns; i++)
            for (int j = 0; j < ns; j++)
                c.soft_D[static_cast<std::size_t>(i) * ns + j] = Dk(i, j);
    }

    in.Qp.resize(n_grid);
    in.Qi.resize(n_grid);
    in.Qx.resize(n_grid);
    in.has_cell.assign(n_grid, 0);
    for (int k = 0; k < n_grid; k++) {
        if (Rf_isNull(Q_p_per_grid[k]) || Rf_isNull(Q_x_per_grid[k])) continue;
        if (Rf_isNull(Q_i_per_grid[k])) continue;
        Rcpp::IntegerVector Qp = Q_p_per_grid[k];
        Rcpp::IntegerVector Qi = Q_i_per_grid[k];
        Rcpp::NumericVector Qx = Q_x_per_grid[k];
        const int nnz = Qx.size();
        if (nnz == 0) continue;
        if (Qp.size() != (R_xlen_t)n_x + 1 || Qi.size() != (R_xlen_t)nnz) continue;
        if (Qp[0] != 0 || Qp[n_x] != nnz) continue;
        bool well_formed = true;
        for (int j = 0; j < n_x && well_formed; j++)
            if (Qp[j] == NA_INTEGER || Qp[j + 1] == NA_INTEGER ||
                Qp[j] > Qp[j + 1]) well_formed = false;
        for (int e = 0; e < nnz && well_formed; e++)
            if (Qi[e] == NA_INTEGER || Qi[e] < 0 || Qi[e] >= n_x)
                well_formed = false;
        if (!well_formed) continue;
        in.Qp[k].assign(Qp.begin(), Qp.end());
        in.Qi[k].assign(Qi.begin(), Qi.end());
        in.Qx[k].assign(Qx.begin(), Qx.end());
        in.has_cell[k] = 1;
    }
    return in;
}

// One CHOLMOD context per thread (common workspace is not thread-safe).
std::vector<std::unique_ptr<tulpa::SparseCholeskySolver>> solver_pool(int nthr) {
    std::vector<std::unique_ptr<tulpa::SparseCholeskySolver>> pool(nthr);
    for (int t = 0; t < nthr; t++)
        pool[t] = std::make_unique<tulpa::SparseCholeskySolver>();
    return pool;
}

inline int omp_tid() {
#ifdef _OPENMP
    return omp_get_thread_num();
#else
    return 0;
#endif
}

} // namespace

// Rcpp entry: per-cell constrained inner-covariance blocks over the outer grid,
// parallel across cells. Holds one p x p block per cell, so it is the door for a
// small idx; cpp_joint_inner_vcov_mixture() is the grid's mixture without them.
//
// Q_*_per_grid : per-cell lower-triangle CSC of Qk (Q_i 0-based rows), as the
//                joint kernel stores them; a NULL, empty or malformed cell
//                yields NULL.
// idx          : 1-based latent indices [dense | field], length p. Every entry
//                must lie in [1, n_x]; so must every A_cols_list entry.
// n_dense      : number of leading dense (fixed-effect) indices; the remaining
//                p - n_dense are field. With field_marginal the field block is
//                returned diagonal-only (off-diagonal 0).
// A_cols_list  : the hard constraint rows (read_constraint_rows; empty list
//                => unconstrained).
// soft_cols_list, soft_D_per_grid : the soft rows and each cell's precision
//                for them (read_vcov_grid_inputs); NULL for none.
// field_marginal : cheap recipe (TRUE, the default) vs full p x p block (FALSE).
// Each cell returns a covariance block, or its fixed block and field diagonal
// under compact extraction. An unavailable cell returns NULL.
//
// [[Rcpp::export]]
Rcpp::List cpp_joint_inner_vcov_blocks(
    Rcpp::List Q_p_per_grid, Rcpp::List Q_i_per_grid, Rcpp::List Q_x_per_grid,
    int n_x, Rcpp::IntegerVector idx, int n_dense,
    Rcpp::List A_cols_list, bool field_marginal = true, int n_threads = 1,
    Rcpp::Nullable<Rcpp::List> soft_cols_list = R_NilValue,
    Rcpp::Nullable<Rcpp::List> soft_D_per_grid = R_NilValue,
    bool compact = false
) {
    if (compact && !field_marginal) tulpa::stop("compact extraction requires field_marginal = TRUE");
    const VcovGridInputs in = read_vcov_grid_inputs(
        Q_p_per_grid, Q_i_per_grid, Q_x_per_grid, n_x, idx, A_cols_list,
        soft_cols_list, soft_D_per_grid);
    const int n_grid = in.n_grid, p = in.p;

    // Shared resolver: the requested count clamped by OMP_THREAD_LIMIT, the
    // environment's max threads, the check-farm core cap and the work count.
    const int nthr = tulpa_omp_team_size_req(n_threads, n_grid);
    auto pool = solver_pool(nthr);

    std::vector<std::vector<double>> results(compact ? 0 : n_grid);
    std::vector<tulpa::InnerVcovStrip> strips(compact ? n_grid : 0);
    std::vector<char> ok(n_grid, 0);
    TulpaParallelError error;

#ifdef _OPENMP
    #pragma omp parallel for schedule(dynamic, 1) num_threads(nthr)
#endif
    for (int k = 0; k < n_grid; k++) {
        if (!in.has_cell[k]) continue;
        error.run([&] {
            bool good = compact ? tulpa::extract_inner_vcov_strip_cell(
                in.Qp[k].data(), in.Qi[k].data(), in.Qx[k].data(), n_x, in.nnz(k),
                in.idx0, n_dense, in.cons[k], field_marginal,
                *pool[omp_tid()], strips[k]) : tulpa::extract_inner_vcov_block_cell(
                in.Qp[k].data(), in.Qi[k].data(), in.Qx[k].data(), n_x, in.nnz(k),
                in.idx0, n_dense, in.cons[k], field_marginal,
                *pool[omp_tid()], results[k]);
            ok[k] = good ? 1 : 0;
        });
    }
    error.rethrow();

    // POD -> Rcpp (single-threaded).
    Rcpp::List out(n_grid);
    for (int k = 0; k < n_grid; k++) {
        if (!ok[k]) { out[k] = R_NilValue; continue; }
        if (compact) {
            const auto& strip = strips[k];
            Rcpp::NumericMatrix fixed(strip.s,strip.s);
            for (int b = 0; b < strip.s; ++b) for (int a = b; a < strip.s; ++a)
                fixed(a,b) = fixed(b,a) = strip.strip[static_cast<std::size_t>(b)*strip.p+a];
            out[k] = Rcpp::List::create(Rcpp::Named("fixed")=fixed,
                Rcpp::Named("field_diag")=Rcpp::wrap(strip.diag));
            continue;
        }
        Rcpp::NumericMatrix Mk(p, p);
        std::copy(results[k].begin(), results[k].end(), Mk.begin());
        out[k] = Mk;
    }
    return out;
}

// Rcpp entry: per-cell variance of a set of sparse LOADINGS of the latent
// vector, a_j = sum_e w[k, e] e_{idx[e]} over column j's entries, under each
// cell's constrained inverse precision:
//
//   Var(a_j' x | theta_k) = a_j' C a_j - G_j' Cap^{-1} G_j,
//
// C the inverse of the cell's anchored precision and the second term the
// sum-to-zero conditioning (InvBlockConstraint). The
// quadratic form is read off one Takahashi selected inversion per cell, so a
// loading's entries must lie on the precision's pattern pairwise -- true of
// coordinates that load the same observations (a BYM2 unit's two components),
// and of a single coordinate. The weights may differ by cell (a non-centred
// block's scale, BYM2's (sigma, rho) mixing).
//
// load_idx : 1-based latent indices of every entry, columns concatenated.
// load_ptr : length m + 1, 0-based start of each column's entries.
// load_w   : n_grid x length(load_idx) weights.
// Returns an n_grid x m matrix; a row whose cell is absent or fails to factor
// is NA.
//
// [[Rcpp::export]]
Rcpp::NumericMatrix cpp_loading_marginal_var(
    Rcpp::List Q_p_per_grid, Rcpp::List Q_i_per_grid, Rcpp::List Q_x_per_grid,
    int n_x, Rcpp::IntegerVector load_idx, Rcpp::IntegerVector load_ptr,
    Rcpp::NumericMatrix load_w, Rcpp::List A_cols_list, int n_threads = 1,
    Rcpp::Nullable<Rcpp::List> soft_cols_list = R_NilValue,
    Rcpp::Nullable<Rcpp::List> soft_D_per_grid = R_NilValue
) {
    const VcovGridInputs in = read_vcov_grid_inputs(
        Q_p_per_grid, Q_i_per_grid, Q_x_per_grid, n_x, Rcpp::IntegerVector(0),
        A_cols_list, soft_cols_list, soft_D_per_grid);
    const int n_grid = in.n_grid;
    const int n_e = load_idx.size();
    const int m = load_ptr.size() - 1;
    if (m < 0 || load_ptr[0] != 0 || load_ptr[m] != n_e)
        tulpa::stop("load_ptr must start at 0 and end at length(load_idx).");
    for (int j = 0; j < m; j++)
        if (load_ptr[j] > load_ptr[j + 1])
            tulpa::stop("load_ptr must be non-decreasing.");
    if (load_w.nrow() != n_grid || load_w.ncol() != n_e)
        tulpa::stop("load_w must be n_grid x length(load_idx).");
    std::vector<int> idx0(n_e), ptr(load_ptr.begin(), load_ptr.end());
    for (int e = 0; e < n_e; e++) {
        const int v = load_idx[e];
        if (v == NA_INTEGER || v < 1 || v > n_x)
            tulpa::stop("load_idx[%d] is not a latent index in [1, %d].", {e + 1, n_x});
        idx0[e] = v - 1;
    }
    std::vector<double> W(load_w.begin(), load_w.end());   // column-major

    const int nthr = tulpa_omp_team_size_req(n_threads, n_grid);
    auto pool = solver_pool(nthr);
    std::vector<double> out(static_cast<std::size_t>(n_grid) * m,
                            NA_REAL);
    TulpaParallelError error;

#ifdef _OPENMP
    #pragma omp parallel for schedule(dynamic, 1) num_threads(nthr)
#endif
    for (int k = 0; k < n_grid; k++) {
        if (!in.has_cell[k]) continue;
        error.run([&] {
            tulpa::SparseCholeskySolver& solver = *pool[omp_tid()];
            tulpa::InvBlockConstraint constr;
            if (!tulpa::fold_cell_constraint(
                    solver, in.Qp[k].data(), in.Qi[k].data(), in.Qx[k].data(),
                    n_x, in.nnz(k), in.cons[k], constr)) return;
            const tulpa::SparseCholeskySolver::SelectedInverse si =
                solver.selected_inversion_full();
            if (si.n != n_x) return;
            std::vector<double> wk(n_e);
            for (int e = 0; e < n_e; e++)
                wk[e] = W[static_cast<std::size_t>(e) * n_grid + k];
            for (int j = 0; j < m; j++) {
                double q = 0.0;
                for (int a = ptr[j]; a < ptr[j + 1]; a++)
                    for (int b = ptr[j]; b < ptr[j + 1]; b++)
                        q += wk[a] * wk[b] * si.at(idx0[a], idx0[b]);
                q -= constr.quad_correction(idx0.data(), wk.data(),
                                            static_cast<std::size_t>(ptr[j]),
                                            static_cast<std::size_t>(ptr[j + 1]));
                out[static_cast<std::size_t>(j) * n_grid + k] = q;
            }
        });
    }
    error.rethrow();

    Rcpp::NumericMatrix res(n_grid, m);
    std::copy(out.begin(), out.end(), res.begin());
    return res;
}

// Rcpp entry: the outer grid's posterior covariance of idx by the law of total
// covariance,
//   V = sum_k w_k [ C_k + (m_k - mbar)(m_k - mbar)' ],  mbar = sum_k w_k m_k,
// with C_k the cell's constrained block as cpp_joint_inner_vcov_blocks() forms
// it, accumulated without ever holding one: each cell is extracted in its
// strip shape (InnerVcovStrip, O(p n_dense) under field_marginal), a batch of
// cells at a time across threads, and added in cell order, so the result does
// not depend on the thread count. Memory is one p x p result plus a batch of
// strips, whatever the grid size.
//
// weights : length n_grid, finite, >= 0, not all 0; normalized here. A cell of
//           zero weight is never extracted.
// modes   : n_grid x p matrix of cell modes on idx (rows aligned with the Q
//           lists), or NULL for the within term alone.
// A positive-weight cell whose block is missing (no stored Q, or its Cholesky
// failed) keeps its weight and contributes its between term only; such cells are
// listed in `failed` (1-based).
//
// Returns list(vcov = p x p, mean = mbar (NULL without modes),
//              dense_blocks = list of n_grid n_dense x n_dense blocks (NULL where
//              not extracted), failed = integer).
//
// [[Rcpp::export]]
Rcpp::List cpp_joint_inner_vcov_mixture(
    Rcpp::List Q_p_per_grid, Rcpp::List Q_i_per_grid, Rcpp::List Q_x_per_grid,
    int n_x, Rcpp::IntegerVector idx, int n_dense,
    Rcpp::List A_cols_list, Rcpp::NumericVector weights,
    Rcpp::Nullable<Rcpp::NumericMatrix> modes = R_NilValue,
    bool field_marginal = true, int n_threads = 1,
    Rcpp::Nullable<Rcpp::List> soft_cols_list = R_NilValue,
    Rcpp::Nullable<Rcpp::List> soft_D_per_grid = R_NilValue
) {
    const VcovGridInputs in = read_vcov_grid_inputs(
        Q_p_per_grid, Q_i_per_grid, Q_x_per_grid, n_x, idx, A_cols_list,
        soft_cols_list, soft_D_per_grid);
    const int n_grid = in.n_grid, p = in.p;
    const int nd = std::max(0, std::min(n_dense, p));
    const int s = tulpa::inner_vcov_strip_width(p, n_dense, field_marginal);

    if (weights.size() != (R_xlen_t)n_grid)
        tulpa::stop("weights has length %d, the grid has %d cells.",
                   {(int)weights.size(), n_grid});
    double w_max = 0.0;
    for (int k = 0; k < n_grid; k++) {
        const double wk = weights[k];
        if (!std::isfinite(wk) || wk < 0.0)
            tulpa::stop("weights[%d] is not a finite non-negative number.", {k + 1});
        w_max = std::max(w_max, wk);
    }
    if (!(w_max > 0.0))
        tulpa::stop("weights carry no mass.");
    std::vector<double> w(n_grid);
    double w_sum = 0.0;
    for (int k = 0; k < n_grid; k++) {
        w[k] = weights[k] / w_max;
        w_sum += w[k];
    }
    for (double& wk : w) wk /= w_sum;

    std::vector<int> cells;
    for (int k = 0; k < n_grid; k++) if (w[k] > 0.0) cells.push_back(k);
    const int m = static_cast<int>(cells.size());

    const bool have_modes = modes.isNotNull();
    Rcpp::NumericMatrix M;
    if (have_modes) {
        M = Rcpp::NumericMatrix(modes);
        if (M.nrow() != n_grid || M.ncol() != p)
            tulpa::stop("modes is %d x %d; expected %d x %d (grid cells x idx).",
                       {M.nrow(), M.ncol(), n_grid, p});
        for (int k : cells)
            for (int a = 0; a < p; a++)
                if (!std::isfinite(M(k, a)))
                    tulpa::stop("modes[%d, %d] is not finite on a cell carrying "
                               "weight.", {k + 1, a + 1});
    }

    const int nthr = tulpa_omp_team_size_req(n_threads, std::max(m, 1));
    auto pool = solver_pool(nthr);

    // Within term: the strip and field diagonal accumulated in cell order.
    std::vector<double> acc_strip(static_cast<std::size_t>(p) * s, 0.0);
    std::vector<double> acc_diag(static_cast<std::size_t>(p - s), 0.0);
    std::vector<std::vector<double>> dense(n_grid);
    std::vector<char> ok(n_grid, 0);

    std::vector<tulpa::InnerVcovStrip> slot(nthr);
    std::vector<char> slot_ok(nthr, 0);
    for (int start = 0; start < m; start += nthr) {
        const int nb = std::min(nthr, m - start);
        TulpaParallelError error;
#ifdef _OPENMP
        #pragma omp parallel for schedule(dynamic, 1) num_threads(nthr)
#endif
        for (int j = 0; j < nb; j++) {
            const int k = cells[start + j];
            slot_ok[j] = 0;
            if (!in.has_cell[k]) continue;
            error.run([&] {
                slot_ok[j] = tulpa::extract_inner_vcov_strip_cell(
                    in.Qp[k].data(), in.Qi[k].data(), in.Qx[k].data(), n_x,
                    in.nnz(k), in.idx0, n_dense, in.cons[k], field_marginal,
                    *pool[omp_tid()], slot[j]) ? 1 : 0;
            });
        }
        error.rethrow();
        for (int j = 0; j < nb; j++) {
            if (!slot_ok[j]) continue;
            const int k = cells[start + j];
            const double wk = w[k];
            const tulpa::InnerVcovStrip& c = slot[j];
            for (int b = 0; b < s; b++) {
                const std::size_t col = static_cast<std::size_t>(b) * p;
                for (int a = b; a < p; a++)
                    acc_strip[col + a] += wk * c.strip[col + a];
            }
            for (int i = 0; i < p - s; i++) acc_diag[i] += wk * c.diag[i];
            std::vector<double>& D = dense[k];
            D.assign(static_cast<std::size_t>(nd) * nd, 0.0);
            for (int b = 0; b < nd; b++)
                for (int a = b; a < nd; a++) {
                    const double v = c.strip[static_cast<std::size_t>(a) +
                                             static_cast<std::size_t>(b) * p];
                    D[static_cast<std::size_t>(a) + static_cast<std::size_t>(b) * nd] = v;
                    D[static_cast<std::size_t>(b) + static_cast<std::size_t>(a) * nd] = v;
                }
            ok[k] = 1;
        }
    }

    Rcpp::NumericMatrix V(p, p);
    Eigen::Map<Eigen::MatrixXd> Vm(V.begin(), p, p);
    Rcpp::RObject mean_out = R_NilValue;
    if (have_modes) {
        Rcpp::NumericVector mbar(p);
        for (int k : cells)
            for (int a = 0; a < p; a++) mbar[a] += w[k] * M(k, a);
        // Between term as one symmetric rank-m update of the weighted
        // deviations, lower triangle.
        Eigen::MatrixXd Dev(p, m);
        for (int j = 0; j < m; j++) {
            const int k = cells[j];
            const double sw = std::sqrt(w[k]);
            for (int a = 0; a < p; a++) Dev(a, j) = sw * (M(k, a) - mbar[a]);
        }
        Vm.selfadjointView<Eigen::Lower>().rankUpdate(Dev);
        mean_out = mbar;
    }
    for (int b = 0; b < s; b++)
        for (int a = b; a < p; a++)
            Vm(a, b) += acc_strip[static_cast<std::size_t>(a) +
                                  static_cast<std::size_t>(b) * p];
    for (int i = s; i < p; i++) Vm(i, i) += acc_diag[i - s];
    for (int b = 0; b < p; b++)
        for (int a = b + 1; a < p; a++) Vm(b, a) = Vm(a, b);

    Rcpp::List dense_out(n_grid);
    std::vector<int> failed;
    for (int k = 0; k < n_grid; k++) {
        if (!ok[k]) {
            dense_out[k] = R_NilValue;
            if (w[k] > 0.0) failed.push_back(k + 1);
            continue;
        }
        Rcpp::NumericMatrix Dk(nd, nd);
        std::copy(dense[k].begin(), dense[k].end(), Dk.begin());
        dense_out[k] = Dk;
    }
    return Rcpp::List::create(
        Rcpp::Named("vcov") = V,
        Rcpp::Named("mean") = mean_out,
        Rcpp::Named("dense_blocks") = dense_out,
        Rcpp::Named("failed") = Rcpp::wrap(failed));
}

// Rcpp entry: draws of one cell's Gaussian conditioned on the constraint rows
// (tulpa::draw_constrained_cell). Q_p / Q_i / Q_x: the cell's lower-triangle
// CSC (Q_i 0-based); A_cols_list: the rows, as cpp_joint_inner_vcov_blocks
// takes them; eps: an n_x x n_draws matrix of standard normals, drawn by the
// caller so R's RNG stream decides the draws. `soft_cols_list` (the same
// shape) and `soft_D` add a penalty S' D S to Q, a precision term the stored
// cell leaves off (a sum-to-zero pin). Returns the n_x x n_draws draws.
//
// [[Rcpp::export]]
Rcpp::NumericMatrix cpp_constrained_cell_draw(
    Rcpp::IntegerVector Q_p, Rcpp::IntegerVector Q_i, Rcpp::NumericVector Q_x,
    int n_x, Rcpp::List A_cols_list, Rcpp::NumericMatrix eps,
    Rcpp::Nullable<Rcpp::List> soft_cols_list = R_NilValue,
    Rcpp::Nullable<Rcpp::NumericMatrix> soft_D = R_NilValue
) {
    Rcpp::List soft_D_list = Rcpp::List::create(
        soft_D.isNull() ? R_NilValue : SEXP(soft_D.get()));
    const VcovGridInputs in = read_vcov_grid_inputs(
        Rcpp::List::create(Q_p), Rcpp::List::create(Q_i), Rcpp::List::create(Q_x),
        n_x, Rcpp::IntegerVector(0), A_cols_list, soft_cols_list, soft_D_list);
    if (!in.has_cell[0])
        tulpa::stop("cpp_constrained_cell_draw(): the cell precision is not a "
                   "well-formed %d x %d lower-triangle CSC.", {n_x, n_x});
    if (eps.nrow() != n_x)
        tulpa::stop("cpp_constrained_cell_draw(): `eps` has %d rows, not n_x = %d.",
                   {static_cast<int>(eps.nrow()), n_x});
    if (soft_D.isNull() && soft_cols_list.isNotNull() &&
        Rcpp::List(soft_cols_list).size() > 0)
        tulpa::stop("cpp_constrained_cell_draw(): soft rows need `soft_D`.");
    const int n_draws = eps.ncol();
    tulpa::SparseCholeskySolver solver;
    std::vector<double> draws;
    const char* why = "";
    if (!tulpa::draw_constrained_cell(in.Qp[0].data(), in.Qi[0].data(),
                                      in.Qx[0].data(), n_x, in.nnz(0),
                                      in.cons[0], eps.begin(), n_draws, solver,
                                      draws, &why))
        tulpa::stop("cpp_constrained_cell_draw(): %s.", {why});
    Rcpp::NumericMatrix out(n_x, n_draws);
    std::copy(draws.begin(), draws.end(), out.begin());
    return out;
}
