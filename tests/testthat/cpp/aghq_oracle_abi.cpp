// Marks an engine-built random-effect oracle as compiled against another
// interface version, as an oracle from a consumer DLL built against an older
// tulpa is.

#include <Rcpp.h>
#include <tulpa/aghq_oracle.h>

// [[Rcpp::export(rng = false)]]
void cpp_test_oracle_set_abi(SEXP oracle, int abi_version) {
    Rcpp::XPtr<tulpa::REGroupOracle> orc(oracle);
    orc->abi_version = abi_version;
}

// [[Rcpp::export(rng = false)]]
int cpp_test_oracle_abi_version() { return tulpa::TULPA_ABI_VERSION; }
