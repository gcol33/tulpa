#include <RcppEigen.h>
#include <tulpa/graph_components.h>
#include "cholmod_view.h"
#include "sparse_cholesky.h"

namespace {

using BymMatrix = Eigen::SparseMatrix<double>;

void factor_bym_precision(BymMatrix& q, tulpa::SparseCholeskySolver& solver) {
    q.makeCompressed();
    auto view = tulpa::cholmod_lower_view(q.rows(), q.outerIndexPtr(),
        q.innerIndexPtr(), q.valuePtr(), q.nonZeros());
    solver.analyze(&view);
    if (!solver.factorize(&view))
        Rcpp::stop("BYM2 component precision is not positive definite.");
}

// With the last node grounded, G is the inverse of the remaining minor,
// padded with a zero at the ground. Centering G on both sides gives L^+.
std::vector<double> centered_grounded_diagonal(const BymMatrix& laplacian) {
    const int m = laplacian.rows(), n = m - 1;
    BymMatrix q = laplacian.topLeftCorner(n, n);
    tulpa::SparseCholeskySolver solver(tulpa::SparseCholeskySolver::Purpose::SelectedInverse);
    factor_bym_precision(q, solver);
    std::vector<double> ones(n, 1.0), sums(n);
    if (!solver.solve(ones.data(), sums.data(), n))
        Rcpp::stop("Could not solve the grounded BYM2 component precision.");
    auto diag = solver.selected_inversion_diagonal();
    if (static_cast<int>(diag.size()) != n)
        Rcpp::stop("Could not compute the grounded BYM2 inverse diagonal.");
    const double mean = std::accumulate(sums.begin(), sums.end(), 0.0) / m / m;
    for (int i = 0; i < n; ++i) diag[i] += mean - 2 * sums[i] / m;
    diag.push_back(mean);
    return diag;
}

// For weights within the symmetry tolerance, chol() reads the upper
// triangle of D-W while D uses actual row sums. Its symmetric completion B
// need not annihilate 1. In difference coordinates T = [e1-e2, ..., em],
// T'11'T/m has just one nonzero entry. Transforming the inverse back needs
// only its diagonal and first off-diagonal.
std::vector<double> augmented_bym_diagonal(const BymMatrix& lower) {
    const int m = lower.rows();
    BymMatrix transform(m, m);
    for (int i = 0; i < m; ++i) {
        transform.insert(i, i) = 1;
        if (i + 1 < m) transform.insert(i + 1, i) = -1;
    }
    BymMatrix b = lower.selfadjointView<Eigen::Lower>();
    BymMatrix q = transform.transpose() * b * transform;
    q.coeffRef(m-1, m-1) += 1.0 / m;
    for (int i = 1; i < m; ++i) q.coeffRef(i, i-1) += 0.0;
    tulpa::SparseCholeskySolver solver(tulpa::SparseCholeskySolver::Purpose::SelectedInverse);
    factor_bym_precision(q, solver);
    auto inv = solver.selected_inversion_full();
    if (inv.n != m) Rcpp::stop("Could not compute the augmented BYM2 inverse diagonal.");
    std::vector<double> diag(m);
    for (int i = 0; i < m; ++i) {
        diag[i] = inv.at(i, i) - 1.0 / m;
        if (i > 0) diag[i] += inv.at(i-1, i-1) - 2 * inv.at(i, i-1);
    }
    return diag;
}

} // namespace

// [[Rcpp::export]]
Rcpp::List cpp_bym2_scaling(const Eigen::Map<Eigen::SparseMatrix<double>>& adjacency) {
    const int n = adjacency.rows();
    if (adjacency.cols() != n) Rcpp::stop("BYM2 adjacency must be square.");
    BymMatrix edges = adjacency + BymMatrix(adjacency.transpose());
    edges.prune(0.0);
    const auto parts = tulpa::graph_partition(n, edges.outerIndexPtr(), edges.innerIndexPtr());
    const int k = parts.n_components();
    Rcpp::List components(k);
    Rcpp::NumericVector scales(k, 1.0), variance(n, 1.0), precision(n);
    std::vector<int> local(n);
    int largest = 0;
    double reference = 1.0;
    for (int c = 0; c < k; ++c) {
        const int m = parts.size(c);
        const int* members = parts.nodes(c);
        Rcpp::IntegerVector nodes(m);
        for (int j = 0; j < m; ++j) {
            const int node = members ? members[j] : j;
            nodes[j] = node + 1;
            local[node] = j;
        }
        components[c] = nodes;
        if (m == 1) continue;
        std::vector<Eigen::Triplet<double>> entries;
        std::vector<double> degree(m, 0.0);
        bool symmetric = true;
        for (int j = 0; j < m; ++j) {
            const int col = nodes[j] - 1;
            for (Eigen::Map<Eigen::SparseMatrix<double>>::InnerIterator e(adjacency, col); e; ++e) {
                if (e.row() == col || e.value() == 0) continue;
                const int i = local[e.row()];
                degree[i] += e.value();
                if (i < j) entries.emplace_back(j, i, -e.value());
                if (e.value() != adjacency.coeff(col, e.row())) symmetric = false;
            }
        }
        for (int j = 0; j < m; ++j) entries.emplace_back(j, j, degree[j]);
        BymMatrix lower(m, m);
        lower.setFromTriplets(entries.begin(), entries.end());
        auto diag = symmetric ? centered_grounded_diagonal(lower) : augmented_bym_diagonal(lower);
        double log_sum = 0.0;
        for (int j = 0; j < m; ++j) {
            variance[nodes[j]-1] = diag[j];
            log_sum += std::log(diag[j]);
        }
        scales[c] = std::exp(-0.5 * log_sum / m);
        if (m > largest) {
            largest = m;
            reference = scales[c];
        }
    }
    for (int c = 0; c < k; ++c) {
        const double ratio = reference / scales[c];
        for (int node : Rcpp::IntegerVector(components[c])) precision[node-1] = ratio * ratio;
    }
    return Rcpp::List::create(Rcpp::_["scale_factor"] = reference,
        Rcpp::_["node_prec"] = precision, Rcpp::_["component_scale"] = scales,
        Rcpp::_["components"] = components, Rcpp::_["variance"] = variance);
}
