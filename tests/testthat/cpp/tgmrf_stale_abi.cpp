// A tgmrf spec registered through the engine's `tulpa_register_tgmrf`
// callable while carrying another interface version, as a user DLL compiled
// against an older tulpa does.

#include <tulpa/tgmrf.h>

namespace {

template <typename T>
Eigen::SparseMatrix<T> stale_Q(const Eigen::Matrix<T, Eigen::Dynamic, 1>& theta) {
    Eigen::SparseMatrix<T> Q(2, 2);
    Q.insert(0, 0) = exp(theta[0]);
    Q.insert(1, 1) = exp(theta[0]);
    Q.makeCompressed();
    return Q;
}

}

// [[Rcpp::export(rng = false)]]
void cpp_test_tgmrf_register_with_abi(std::string id, int abi_version) {
    static tulpa::tgmrf_backend::TgmrfSpec spec;
    spec.abi_version = abi_version;
    spec.Q_double = &stale_Q<double>;
    auto registrar = reinterpret_cast<tulpa::tgmrf_backend::RegisterFn>(
        R_GetCCallable("tulpa", "tulpa_register_tgmrf"));
    registrar(id.c_str(), &spec);
}

// [[Rcpp::export(rng = false)]]
int cpp_test_tgmrf_abi_version() { return tulpa::TULPA_ABI_VERSION; }
