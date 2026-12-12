// Resolution of a registered C callable from threads other than R's main one.

#include <Rcpp.h>
#include <tulpa/nuts_api.h>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {
// The message a getter's call from a new thread raised, or "" when it returned.
std::string call_off_main() {
    std::string message;
    std::thread worker([&] {
        try { tulpa::omp_max_threads(0); }
        catch (const std::logic_error& e) { message = e.what(); }
    });
    worker.join();
    return message;
}
}

// [[Rcpp::export(rng = false)]]
Rcpp::List cpp_test_ccallable_threads() {
    const std::string before = call_off_main();
    const int cap = tulpa::omp_max_threads(0);
    std::vector<int> caps(8, -1);
    std::vector<std::thread> workers;
    for (int t = 0; t < 8; ++t)
        workers.emplace_back([&caps, t] { caps[t] = tulpa::omp_max_threads(0); });
    for (auto& w : workers) w.join();
    return Rcpp::List::create(Rcpp::Named("before") = before, Rcpp::Named("cap") = cap,
                              Rcpp::Named("worker_caps") = caps);
}
