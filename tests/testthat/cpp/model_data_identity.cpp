#include <Rcpp.h>
#include <cstdint>
#include <cstdio>
#include <tulpa/model_data.h>

// The cache identity of a ModelData constructed in this DLL: its id and the
// address of the counter the id was drawn from.
// [[Rcpp::export(rng = false)]]
Rcpp::List cpp_test_model_data_identity() {
    tulpa::ModelData data;
    const tulpa::ModelData copy = data;
    char domain[32];
    std::snprintf(domain, sizeof(domain), "%p", data.id_domain);
    return Rcpp::List::create(
        Rcpp::Named("id") = static_cast<double>(data.unique_id),
        Rcpp::Named("domain") = std::string(domain),
        Rcpp::Named("copy_keeps_key") =
            copy.unique_id == data.unique_id && copy.id_domain == data.id_domain);
}
