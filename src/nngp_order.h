#ifndef TULPA_NNGP_ORDER_H
#define TULPA_NNGP_ORDER_H

#include "tulpa_stop.h"
#include <vector>

namespace tulpa {

// Each location appears once in the zero-based Vecchia ordering.
template <typename Order>
inline void check_nngp_order(const Order& order, int n) {
    if (order.size() != static_cast<std::size_t>(n)) {
        tulpa::stop("length(nn_order) is %d; expected %d.",
                    {static_cast<int>(order.size()), n});
    }
    std::vector<bool> seen(n, false);
    for (int i = 0; i < n; ++i) {
        const int o = order[i];
        if (o < 0 || o >= n) {
            tulpa::stop("nn_order[%d] is %d; must be a 0-based location index "
                        "in [0, %d).", {i + 1, o, n});
        }
        if (seen[o]) tulpa::stop("NNGP location order must be a permutation.");
        seen[o] = true;
    }
}

} // namespace tulpa
#endif
