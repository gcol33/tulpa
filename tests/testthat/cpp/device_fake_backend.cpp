// A host-memory stand-in for an accelerator backend, registered through the
// same "tulpa_device_register" callable tulpaGPU uses. It factors on the CPU
// and can return a deliberately wrong factor, so the engine's verification of
// device factors and its registration checks run without a GPU.

#include <Rcpp.h>
#include <R_ext/Rdynload.h>
#include <cmath>
#include <cstring>
#include <memory>
#include <string>
#include <vector>
#include "tulpa/device_backend.h"

namespace {
using namespace tulpa::device;

// "exact": column-major lower factors. "flip": the first matrix's (1, 0)
// entry changes sign, which leaves every diagonal of L L' unchanged.
// "row_major": factors written in the transposed layout. "scatter_fail": a
// dense scatter route whose every launch fails.
std::string fault = "exact";

class FailingScatterRoute final : public DenseScatterRoute {
public:
    void bind(const double*, int, int) override {}
    Status apply(const double*, const double*, double*, double*, BatchView*) override {
        return Status::read("fake", 1, "dense scatter");
    }
};

class FakeBackend final : public Backend {
public:
    Status initialize() override { return {}; }
    Info info() override { Info out; out.available = true; out.name = "fake"; return out; }
    Status supports(Capability) override { return {}; }
    std::vector<Threshold> thresholds() override { return {}; }
    Status memory(std::size_t& free, std::size_t& total) override { free = total = 0; return {}; }
    std::unique_ptr<DenseBasisRoute> dense_basis() override { return nullptr; }
    std::unique_ptr<DenseFactorRoute> dense_factor() override { return nullptr; }
    std::unique_ptr<DenseScatterRoute> dense_scatter() override {
        if (fault == "scatter_fail") return std::unique_ptr<DenseScatterRoute>(new FailingScatterRoute);
        return nullptr;
    }
    std::unique_ptr<SparseFactorRoute> sparse_factor() override { return nullptr; }
    std::unique_ptr<LikelihoodRoute> likelihood(const ObservationPlan&) override { return nullptr; }
    Status cross_product(const double*, int, int, const double*, int, double*) override {
        return Status::read("fake", -1, "cross_product");
    }
    Status cholesky_adjoint(const double*, const double*, double*, int) override {
        return Status::read("fake", -1, "cholesky_adjoint");
    }
    Status axpy(const double* x, double* y, double a, int n) override {
        for (int i = 0; i < n; ++i) y[i] += a * x[i];
        return {};
    }
    Status cholesky_batch(double* matrices, int n, int count) override {
        const std::size_t stride = static_cast<std::size_t>(n) * n;
        for (int b = 0; b < count; ++b) {
            double* A = matrices + b * stride;
            std::vector<double> L(stride, 0.0);
            for (int j = 0; j < n; ++j) {
                double d = A[j * n + j];
                for (int k = 0; k < j; ++k) d -= L[k * n + j] * L[k * n + j];
                if (!(d > 0)) return Status::read("fake", 1, "cholesky_batch");
                L[j * n + j] = std::sqrt(d);
                for (int i = j + 1; i < n; ++i) {
                    double v = A[j * n + i];
                    for (int k = 0; k < j; ++k) v -= L[k * n + i] * L[k * n + j];
                    L[j * n + i] = v / L[j * n + j];
                }
            }
            if (fault == "flip" && b == 0 && n > 1) L[0 * n + 1] = -L[0 * n + 1];
            if (fault == "row_major")
                for (int r = 0; r < n; ++r) for (int c = 0; c < n; ++c)
                    A[r * n + c] = c <= r ? L[c * n + r] : 0.0;
            else std::copy(L.begin(), L.end(), A);
        }
        return {};
    }
};

FakeBackend& fake() { static FakeBackend instance; return instance; }

std::string attach(Backend* backend, const BackendLayout* layout) {
    auto registrar = reinterpret_cast<RegisterBackendFn>(
        R_GetCCallable("tulpa", "tulpa_device_register"));
    char reason[512] = {};
    Host* host = registrar(backend, layout, reason, sizeof(reason));
    return host ? std::string() : std::string(reason);
}
}

// Registers the fake backend with the given fault mode; returns "" on
// success, else the engine's refusal.
// [[Rcpp::export]]
std::string cpp_fake_device_register(std::string mode) {
    fault = mode;
    const BackendLayout layout = backend_layout();
    return attach(&fake(), &layout);
}

// The engine's refusal of a malformed registration: "backend" passes no
// backend, "layout" no layout, "abi" a layout of another interface version.
// [[Rcpp::export]]
std::string cpp_fake_device_register_invalid(std::string what) {
    BackendLayout layout = backend_layout();
    if (what == "backend") return attach(nullptr, &layout);
    if (what == "layout") return attach(&fake(), nullptr);
    layout.abi += 1;
    return attach(&fake(), &layout);
}

// [[Rcpp::export]]
void cpp_fake_device_unregister() {
    auto detach = reinterpret_cast<UnregisterBackendFn>(
        R_GetCCallable("tulpa", "tulpa_device_unregister"));
    detach(&fake());
}
