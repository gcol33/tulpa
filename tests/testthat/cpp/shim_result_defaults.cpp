// Default-initialises each C-callable result struct in storage filled with a
// nonzero byte pattern and reports whether every buffer pointer reads null,
// which is what makes free_buffers() safe on an instance no shim populated.

#include <Rcpp.h>
#include <cstring>
#include <new>
#include <tulpa/nuts_api.h>
#include <tulpa/ess_api.h>
#include <tulpa/laplace_api.h>
#include <tulpa/pg_api.h>
#include <tulpa/sghmc_api.h>
#include <tulpa/smc_api.h>
#include <tulpa/vi_api.h>

namespace {
template <class T, class Check>
bool fresh(Check check) {
    alignas(T) unsigned char storage[sizeof(T)];
    std::memset(storage, 0xA5, sizeof(T));
    T* value = new (storage) T;
    const bool ok = check(*value);
    value->~T();
    return ok;
}
}

// [[Rcpp::export(rng = false)]]
Rcpp::LogicalVector cpp_test_shim_result_defaults() {
    using namespace tulpa;
    return Rcpp::LogicalVector::create(
        Rcpp::Named("NUTSResult") = fresh<NUTSResult>([](const NUTSResult& r) {
            return !r.samples && !r.log_prob && !r.accept_prob && !r.divergent &&
                !r.treedepth && !r.inv_metric_out && !r.final_position &&
                !r.n_leapfrog && !r.energy && !r.spatial_draws && !r.unstructured_draws; }),
        Rcpp::Named("ESSShimResult") = fresh<ESSShimResult>([](const ESSShimResult& r) {
            return !r.samples && !r.log_lik; }),
        Rcpp::Named("LaplaceShimResult") = fresh<LaplaceShimResult>([](const LaplaceShimResult& r) {
            return !r.mode; }),
        Rcpp::Named("PGShimResult") = fresh<PGShimResult>([](const PGShimResult& r) {
            return !r.beta && !r.re && !r.sigma_re && !r.eta && !r.r_disp &&
                !r.spatial && !r.tau_spatial; }),
        Rcpp::Named("SGSamplerShimResult") = fresh<SGSamplerShimResult>([](const SGSamplerShimResult& r) {
            return !r.samples && !r.log_lik && !r.epsilon_history; }),
        Rcpp::Named("SMCShimResult") = fresh<SMCShimResult>([](const SMCShimResult& r) {
            return !r.particles && !r.log_weights && !r.tempered_particles; }),
        Rcpp::Named("VIShimResult") = fresh<VIShimResult>([](const VIShimResult& r) {
            return !r.mu && !r.Sigma && !r.L_factor && !r.d_diag && !r.elbo_history &&
                !r.samples; }));
}
