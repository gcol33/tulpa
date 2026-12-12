#ifndef TULPA_SPATIAL_RECONSTRUCTION_H
#define TULPA_SPATIAL_RECONSTRUCTION_H

#include "nuts_api.h"

namespace tulpa {

// Input rows are native ModelData coordinates, before field storage transforms.
// Outputs are row-major n_sample by field size (n_spatial_units or GP n_obs). draw selects Gaussian
// conditional field draws; false returns conditional modes.
using SpatialReconstructionFn = void(*)(const ModelData* data, const ParamLayout* layout,
    const double* samples, int n_sample, unsigned int seed, bool draw,
    double* structured, double* unstructured);

inline SpatialReconstructionFn get_spatial_reconstruction_fn() {
    static std::atomic<SpatialReconstructionFn> slot{nullptr};
    return ccallable::callable(slot, "tulpa", "tulpa_reconstruct_collapsed_spatial");
}

}
#endif
