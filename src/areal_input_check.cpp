// areal_input_check.cpp
// Definition of check_areal_adjacency, declared in areal_input_check.h.

#include <RcppEigen.h>
#include "tulpa_stop.h"
#include "areal_input_check.h"
#include <tulpa/graph_components.h>

namespace tulpa {

static void check_adjacency_structure(
    const Rcpp::IntegerVector& adj_row_ptr,
    const Rcpp::IntegerVector& adj_col_idx,
    int n_spatial_units,
    const char* who
) {
    if (static_cast<int>(adj_row_ptr.size()) != n_spatial_units + 1) {
        tulpa::stop("%s: length(adj_row_ptr) (%d) must be n_spatial_units + 1 "
                   "(%d).", {who, static_cast<int>(adj_row_ptr.size()),
                   n_spatial_units + 1});
    }
    if (adj_row_ptr[0] != 0) {
        tulpa::stop("%s: adj_row_ptr[1] (%d) must be 0 (CSR row pointers are "
                   "0-based).", {who, adj_row_ptr[0]});
    }
    for (int s = 0; s < n_spatial_units; s++) {
        if (adj_row_ptr[s + 1] < adj_row_ptr[s]) {
            tulpa::stop("%s: adj_row_ptr is not non-decreasing at site %d "
                       "(%d then %d).", {who, s + 1, adj_row_ptr[s],
                       adj_row_ptr[s + 1]});
        }
    }
    if (adj_row_ptr[n_spatial_units] != static_cast<int>(adj_col_idx.size())) {
        tulpa::stop("%s: adj_row_ptr[n_spatial_units + 1] (%d) must equal "
                   "length(adj_col_idx) (%d).", {who,
                   adj_row_ptr[n_spatial_units],
                   static_cast<int>(adj_col_idx.size())});
    }
    for (int k = 0; k < static_cast<int>(adj_col_idx.size()); k++) {
        if (adj_col_idx[k] < 0 || adj_col_idx[k] >= n_spatial_units) {
            tulpa::stop("%s: adj_col_idx[%d] (%d) is outside [0, %d). Neighbour "
                       "columns are 0-based.", {who, k + 1, adj_col_idx[k],
                       n_spatial_units});
        }
    }
}

void check_areal_adjacency(
    const Rcpp::IntegerVector& adj_row_ptr,
    const Rcpp::IntegerVector& adj_col_idx,
    const Rcpp::IntegerVector& n_neighbors,
    int n_spatial_units,
    const char* who
) {
    if (n_spatial_units < 1) {
        tulpa::stop("%s: n_spatial_units (%d) must be at least 1.",
                   {who, n_spatial_units});
    }
    if (static_cast<int>(n_neighbors.size()) != n_spatial_units) {
        tulpa::stop("%s: length(n_neighbors) (%d) must equal n_spatial_units "
                   "(%d).", {who, static_cast<int>(n_neighbors.size()),
                   n_spatial_units});
    }
    check_adjacency_structure(adj_row_ptr, adj_col_idx, n_spatial_units, who);
    // The diagonal of D - rho W counts the edges in the same row of W.
    for (int s = 0; s < n_spatial_units; ++s) {
        const int degree = adj_row_ptr[s + 1] - adj_row_ptr[s];
        if (n_neighbors[s] != degree) {
            tulpa::stop("%s: n_neighbors[%d] must equal the CSR row length (%d).",
                        {who, s + 1, degree});
        }
    }
}

} // namespace tulpa

// [[Rcpp::export]]
Rcpp::IntegerVector cpp_graph_component_labels(Rcpp::IntegerVector ptr,
                                              Rcpp::IntegerVector indices) {
    if (ptr.size() == 0) Rcpp::stop("A compressed adjacency needs an initial pointer.");
    const int n = ptr.size() - 1;
    tulpa::check_adjacency_structure(ptr, indices, n, "cpp_graph_component_labels");
    std::vector<int> labels;
    tulpa::label_graph_components(n, ptr.begin(), indices.begin(), 0, labels);
    return Rcpp::wrap(labels);
}
