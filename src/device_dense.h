#ifndef TULPA_DEVICE_DENSE_H
#define TULPA_DEVICE_DENSE_H

#include "device.h"
#include <cstdint>
#include <memory>

namespace tulpa { namespace device {

// Names one buffer for as long as its owner keeps it alive and unchanged. An
// address can be freed and handed to another buffer within one fit, while the
// pair (generation, domain) is never issued twice: a ModelData's
// (unique_id, id_domain), or fresh_identity(). A basis read under an identity
// is retained without rereading its entries; one read without an identity is
// compared with the buffer on every call.
struct BufferIdentity {
    std::uint64_t generation = 0;
    const void* domain = nullptr;
    bool named() const { return domain != nullptr; }
    bool operator==(const BufferIdentity& other) const {
        return generation == other.generation && domain == other.domain;
    }
    bool operator!=(const BufferIdentity& other) const { return !(*this == other); }
};
BufferIdentity fresh_identity();
// The identity of a buffer a ModelData owns: its construction's id.
template<class Model>
BufferIdentity owner_identity(const Model& model) { return {model.unique_id, model.id_domain}; }

// Matrices crossing this interface are column-major unless row_major is set.
// A factor owns its device workspace across evaluations and multiple solves.
class DenseFactor {
    struct Impl;
    std::unique_ptr<Impl> impl_;
public:
    DenseFactor();
    ~DenseFactor();
    DenseFactor(const DenseFactor&) = delete;
    DenseFactor& operator=(const DenseFactor&) = delete;
    bool factorize(const double* matrix, int n, bool row_major,
                   const std::string& operation, double nugget = 0.0,
                   int variant = 0);
    bool covariance(const std::vector<double>& times, double sigma2, double phi,
                    int kind, double period, double nugget,
                    const std::string& operation, int variant = 0);
    bool projected(const double* projector, BufferIdentity projector_identity, int n,
                   const double* weights, const double* residual, const double* prior,
                   bool prior_row_major, double prior_scale, double constant_augmentation,
                   double* linear, const std::string& operation);
    bool solve(const double* rhs, double* out, int columns = 1,
               DenseSystem system = DenseSystem::Symmetric);
    bool lower(double* out, bool row_major = false);
    double log_determinant() const;
    bool used_cuda() const;
};

// A basis with a named identity is retained on the device; changing weights and
// coefficients are uploaded separately from the basis.
class DenseBasis {
    friend class DenseFactor;
    struct Impl;
    std::unique_ptr<Impl> impl_;
public:
    explicit DenseBasis(BufferIdentity identity = {});
    ~DenseBasis();
    DenseBasis(const DenseBasis&) = delete;
    DenseBasis& operator=(const DenseBasis&) = delete;
    bool apply(const double* basis, int rows, int columns, bool row_major,
               const double* coefficients, double* out, bool transpose = false,
               const std::string& operation = "",
               std::size_t dispatch_size = 0, int dispatch_variant = -1);
    bool gram(const double* basis, int rows, int columns, bool row_major,
              const double* weights, const double* scale, double* out,
              const std::string& operation = "hsgp_crossprod",
              std::size_t dispatch_size = 0, int dispatch_variant = -1);
};

DenseFactor& dense_factor(const std::string& operation);
// This thread's basis workspace for the buffer at `data` under `identity`.
DenseBasis& dense_basis(const double* data, BufferIdentity identity = {});
bool cholesky_adjoint(const double* lower_row_major, const double* adjoint_row_major,
                      double* out_row_major, int n);
bool cross_product(const double* left, int rows, int columns, const double* right,
                   int right_columns, double* out);
int cross_variant(int left_columns, int right_columns);
bool projected_precision(const double* projector, BufferIdentity projector_identity,
                          int n, const double* weights,
                          const double* residual, double* matrix, double* linear,
                          const std::string& operation);

} }
#endif
