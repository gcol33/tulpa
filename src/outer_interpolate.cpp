#include <RcppEigen.h>
#include "tulpa_stop.h"
#include <algorithm>
#include <array>
#include <vector>
#include <random>
#include <limits>
#include <cmath>
#include <functional>
#include <unordered_map>
#include <cstdint>
#include <cstring>
#include "fastmath.h"
#include "sobol.h"

#include "outer_spline.h"

namespace tulpa_outer_mixture {

struct Value { double cdf, density; };

// The standard normal distribution function and density at z, from the rational
// approximations of Cody (1969, Math. Comp. 23, 631-637) on |z| below 0.67449,
// below sqrt(32) and beyond. The tail forms scale the exponential the density
// needs, so the pair costs one exponential.
static inline Value standard_normal(double z) {
    constexpr double inv_sqrt_2pi = 0.39894228040143267794;
    const double y = std::abs(z), square = z * z;
    const double kernel = tulpa::fastmath::exp(-0.5 * square);
    const double density = inv_sqrt_2pi * kernel;
    if (y <= 0.67448975) {
        const double numerator = (((0.065682337918207449113 * square + 2.2352520354606839287) *
            square + 161.02823106855587881) * square + 1067.6894854603709582) * square +
            18154.981253343561249;
        const double denominator = (((square + 47.20258190468824187) * square +
            976.09855173777669322) * square + 10260.932208618978205) * square +
            45507.789335026729956;
        return {0.5 + z * numerator / denominator, density};
    }
    double ratio;
    if (y <= 5.65685424949238019521) {
        constexpr double c[] = {1.0765576773720192317e-8, 0.39894151208813466764,
            8.8831497943883759412, 93.506656132177855979, 597.27027639480026226,
            2494.5375852903726711, 6848.1904505362823326, 11602.651437647350124,
            9842.7148383839780218};
        constexpr double d[] = {1, 22.266688044328115691, 235.38790178262499861,
            1519.377599407554805, 6485.558298266760755, 18615.571640885098091,
            34900.952721145977266, 38912.003286093271411, 19685.429676859990727};
        double numerator = c[0], denominator = d[0];
        for (int i = 1; i < 9; ++i) {
            numerator = numerator * y + c[i];
            denominator = denominator * y + d[i];
        }
        ratio = numerator / denominator;
    } else {
        constexpr double p[] = {0.02307344176494017303, 0.21589853405795699,
            0.1274011611602473639, 0.022235277870649807, 0.001421619193227893466,
            2.9112874951168792e-5};
        constexpr double q[] = {1, 1.28426009614491121, 0.468238212480865118,
            0.0659881378689285515, 0.00378239633202758244, 7.29751555083966205e-5};
        const double inverse = 1 / square;
        double numerator = p[0], denominator = q[0];
        for (int i = 1; i < 6; ++i) {
            numerator = numerator * inverse + p[i];
            denominator = denominator * inverse + q[i];
        }
        ratio = (inv_sqrt_2pi - inverse * numerator / denominator) / y;
    }
    const double tail = ratio * kernel;
    return {z > 0 ? 1 - tail : tail, density};
}

static inline Value evaluate(const Rcpp::NumericMatrix& mu,
    const Rcpp::NumericMatrix& sd, const Rcpp::NumericVector& mass, int column,
    double x) {
    double cdf = 0, density = 0, cdf_error = 0, density_error = 0;
    for (int i = 0; i < mu.nrow(); ++i) {
        const double s = sd(i, column), distance = x - mu(i, column);
        const Value unit = s > 0 ? standard_normal(distance / s) : Value{distance >= 0 ? 1.0 : 0.0, 0.0};
        const double c = mass[i] * unit.cdf - cdf_error;
        const double next_cdf = cdf + c;
        cdf_error = (next_cdf - cdf) - c;
        cdf = next_cdf;
        if (s > 0) {
            const double f = mass[i] * unit.density / s - density_error;
            const double next_density = density + f;
            density_error = (next_density - density) - f;
            density = next_density;
        }
    }
    return {cdf, density};
}

} // namespace tulpa_outer_mixture

// [[Rcpp::export]]
Rcpp::IntegerVector cpp_nl_axis_row_id(Rcpp::NumericMatrix points, int axis) {
    const int d = points.ncol();
    if (axis < 1 || axis > d) tulpa::stop("The conditional axis must name a matrix column.");
    struct Hash {
        std::size_t operator()(const std::vector<std::uint64_t>& key) const {
            std::size_t value = 0;
            for (auto bits : key) value ^= std::hash<std::uint64_t>{}(bits) +
                static_cast<std::size_t>(0x9e3779b9) + (value << 6) + (value >> 2);
            return value;
        }
    };
    std::unordered_map<std::vector<std::uint64_t>, int, Hash> groups;
    groups.reserve(points.nrow());
    std::vector<std::uint64_t> key;
    key.reserve(d - 1);
    Rcpp::IntegerVector out(points.nrow());
    for (int i = 0; i < points.nrow(); ++i) {
        key.clear();
        for (int j = 0; j < d; ++j) if (j != axis - 1) {
            double value = points(i, j);
            if (R_IsNA(value)) value = NA_REAL;
            else if (std::isnan(value)) value = R_NaN;
            std::uint64_t bits;
            std::memcpy(&bits, &value, sizeof(bits));
            key.push_back(bits);
        }
        const auto inserted = groups.emplace(key, static_cast<int>(groups.size()) + 1);
        out[i] = inserted.first->second;
    }
    return out;
}

// [[Rcpp::export]]
Rcpp::NumericVector cpp_nl_group_logsumexp(Rcpp::NumericVector values,
    Rcpp::IntegerVector groups, int n_groups) {
    if (values.size() != groups.size() || n_groups < 0)
        tulpa::stop("Log-sum-exp groups have inconsistent dimensions.");
    const double negative_infinity = -std::numeric_limits<double>::infinity();
    Rcpp::NumericVector maximum(n_groups, negative_infinity);
    std::vector<bool> invalid(n_groups, false);
    std::vector<long double> sum(n_groups, 0);
    for (R_xlen_t i = 0; i < values.size(); ++i) {
        const int label = groups[i];
        if (label == NA_INTEGER || label < 1 || label > n_groups)
            tulpa::stop("Log-sum-exp group indices must lie within their declared range.");
        const int group = label - 1;
        const double value = values[i];
        if (std::isnan(value) || value == std::numeric_limits<double>::infinity())
            invalid[group] = true;
        else maximum[group] = std::max(maximum[group], value);
    }
    for (R_xlen_t i = 0; i < values.size(); ++i) {
        const int group = groups[i] - 1;
        if (!invalid[group] && std::isfinite(maximum[group]))
            sum[group] += std::exp(values[i] - maximum[group]);
    }
    for (int group = 0; group < n_groups; ++group) {
        if (invalid[group] || !std::isfinite(maximum[group]))
            maximum[group] = negative_infinity;
        else maximum[group] += std::log(static_cast<double>(sum[group]));
    }
    return maximum;
}

// [[Rcpp::export]]
Rcpp::NumericMatrix cpp_nl_mixture_quantiles(Rcpp::NumericMatrix mu,
    Rcpp::NumericMatrix sd, Rcpp::NumericVector mass, Rcpp::NumericVector probability,
    Rcpp::NumericVector center, Rcpp::NumericVector scale, int max_iter = 80) {
    const int n = mu.nrow(), p = mu.ncol();
    if (n < 1 || p < 1 || sd.nrow() != n || sd.ncol() != p || mass.size() != n ||
        center.size() != p || scale.size() != p || max_iter < 1)
        tulpa::stop("Gaussian mixture dimensions are inconsistent.");
    Rcpp::NumericMatrix out(p, probability.size());
    for (double weight : mass) if (!std::isfinite(weight) || weight < 0)
        tulpa::stop("Gaussian mixture masses must be finite and nonnegative.");
    const double epsilon = 8 * std::numeric_limits<double>::epsilon();
    for (int j = 0; j < p; ++j) {
        double lower = std::numeric_limits<double>::infinity(), upper = -lower;
        for (int i = 0; i < n; ++i) {
            if (!std::isfinite(mu(i, j)) || !std::isfinite(sd(i, j)) || sd(i, j) < 0)
                tulpa::stop("Gaussian mixture locations and scales must be finite, with nonnegative scales.");
            lower = std::min(lower, mu(i, j) - 10 * sd(i, j));
            upper = std::max(upper, mu(i, j) + 10 * sd(i, j));
        }
        for (int k = 0; k < probability.size(); ++k) {
            const double target = probability[k];
            if (std::isnan(target)) { out(j, k) = NA_REAL; continue; }
            double lo = lower, hi = upper;
            double x = center[j] + scale[j] * R::qnorm5(target, 0, 1, true, false);
            if (!std::isfinite(x) || x <= lo || x >= hi) x = lo / 2 + hi / 2;
            for (int iteration = 0; ; ++iteration) {
                if (iteration % 32 == 0) Rcpp::checkUserInterrupt();
                const bool newton = iteration < max_iter;
                const auto value = tulpa_outer_mixture::evaluate(mu, sd, mass, j, x);
                const bool below = value.cdf < target;
                if (below) lo = x; else hi = x;
                const double tolerance = std::max(std::numeric_limits<double>::denorm_min(),
                    epsilon * std::max(scale[j], std::abs(x)));
                if (hi - lo <= tolerance) break;
                double proposed = lo / 2 + hi / 2;
                if (newton) {
                    const double step = (value.cdf - target) / value.density;
                    if (std::isfinite(step) && std::abs(step) <= tolerance) {
                        const double adjacent = x + (below ? tolerance : -tolerance);
                        const double cdf = tulpa_outer_mixture::evaluate(mu, sd, mass, j, adjacent).cdf;
                        if (below ? cdf >= target : cdf < target) break;
                    } else {
                        const double candidate = x - step;
                        if (std::isfinite(candidate) && candidate > lo && candidate < hi)
                            proposed = candidate;
                    }
                }
                x = proposed;
            }
            out(j, k) = x;
        }
    }
    return out;
}

// Invert successive conditional CDFs of a positive multilinear density on a
// regular unit cube. Each marginal integrates the trailing linear segments
// exactly by the trapezoidal rule.
// [[Rcpp::export]]
Rcpp::List cpp_outer_multilinear_read(Rcpp::NumericMatrix uniform,
                                      Rcpp::NumericVector density, int order) {
    const int d = uniform.ncol();
    if (d != 4 || order < 2) tulpa::stop("Invalid multilinear read dimensions.");
    std::array<std::size_t, 4> stride = {1, 0, 0, 0};
    const auto size = static_cast<std::size_t>(density.size());
    for (int j = 1; j < d; ++j) {
        if (stride[j - 1] > size / order) tulpa::stop("Incomplete read density tensor.");
        stride[j] = stride[j - 1] * order;
    }
    if (stride.back() > size / order || stride.back() * order != size)
        tulpa::stop("The read density must cover the entire tensor.");
    std::array<std::vector<double>, 4> marginal;
    marginal.back().assign(density.begin(), density.end());
    for (double y : marginal.back())
        if (!(y > 0) || !std::isfinite(y)) tulpa::stop("Invalid read density.");
    for (int j = d - 1; j > 0; --j) {
        marginal[j - 1].resize(stride[j]);
        for (std::size_t i = 0; i < stride[j]; ++i) {
            double sum = 0;
            for (int k = 0; k < order; ++k)
                sum += marginal[j][i + k * stride[j]] *
                    (k == 0 || k + 1 == order ? 0.5 : 1.0);
            marginal[j - 1][i] = sum / (order - 1);
        }
    }
    Rcpp::NumericMatrix points(uniform.nrow(), d);
    Rcpp::NumericVector jacobian(uniform.nrow());
    std::vector<double> height(order), area(order);
    for (int row = 0; row < uniform.nrow(); ++row) {
        std::array<std::size_t, 16> index{};
        std::array<double, 16> weight{};
        weight[0] = 1;
        int corners = 1;
        for (int j = 0; j < d; ++j) {
            for (int k = 0; k < order; ++k) {
                height[k] = 0;
                for (int h = 0; h < corners; ++h)
                    height[k] += weight[h] * marginal[j][index[h] + k * stride[j]];
                area[k] = k ? area[k - 1] + (height[k - 1] + height[k]) / 2 : 0;
            }
            const double u = uniform(row, j);
            if (!(u >= 0 && u <= 1)) tulpa::stop("Read coordinates must be in [0, 1].");
            const double target = u * area.back();
            const int bin = std::min(order - 2, static_cast<int>(
                std::upper_bound(area.begin() + 1, area.end(), target) - area.begin()) - 1);
            const double mass = target - area[bin];
            const double a = height[bin], b = height[bin + 1];
            const double h = std::sqrt(std::max(0.0, a * a + 2 * (b - a) * mass));
            const double t = std::clamp(2 * mass / (a + h), 0.0, 1.0);
            points(row, j) = (bin + t) / (order - 1);
            jacobian[row] += std::log(area.back() / (order - 1)) -
                std::log((1 - t) * a + t * b);
            for (int c = 0; c < corners; ++c) {
                index[c] += bin * stride[j];
                index[c + corners] = index[c] + stride[j];
                weight[c + corners] = weight[c] * t;
                weight[c] *= 1 - t;
            }
            corners *= 2;
        }
    }
    return Rcpp::List::create(Rcpp::_["points"] = points, Rcpp::_["log_jacobian"] = jacobian);
}

// The squared radius sums the two exponential-reference semivariances at
// their fields' RMS pair distances. The angle allocates this sum. At fixed
// lengths converting each semivariance to variance translates its log, with
// unit Jacobian. A field at one location uses its marginal variance.
// The reference density is relative to d log(var1) d log(phi1)
// d log(var2) d log(phi2), the measure of the marginal kernel.
// [[Rcpp::export]]
Rcpp::List cpp_outer_gp_polar(Rcpp::NumericMatrix q, double center, double scale,
                              Rcpp::NumericVector lengths, Rcpp::NumericVector distance,
                              bool inverse = false) {
    if (q.ncol() != 4 || lengths.size() != 2 || distance.size() != 2 || !(scale > 0))
        tulpa::stop("Invalid two-field polar quadrature coordinates.");
    Rcpp::NumericMatrix points(q.nrow(), 4);
    Rcpp::NumericVector log_density(q.nrow());
    const double pi = std::acos(-1.0);
    for (int i = 0; i < q.nrow(); ++i) {
        std::array<double, 2> fraction_var;
        double log_length_density = 0;
        for (int k = 0; k < 2; ++k) {
            const double x = q(i, 2 * k + 1);
            const double v = inverse ? x / (x + lengths[k]) : x;
            const double phi = inverse ? x : lengths[k] * v / (1 - v);
            fraction_var[k] = distance[k] > 0 ? -std::expm1(-distance[k] / phi) : 1;
            points(i, 2 * k + 1) = inverse ? v : phi;
            log_length_density += std::log(v) + std::log1p(-v);
        }
        const double z = inverse ? (0.5 * std::log(q(i, 0) * fraction_var[0] +
            q(i, 2) * fraction_var[1]) - center) / scale : q(i, 0);
        const double fraction = inverse ?
            2 * std::atan2(std::sqrt(q(i, 2) * fraction_var[1]),
                           std::sqrt(q(i, 0) * fraction_var[0])) / pi : q(i, 2);
        const double radius = std::exp(center + scale * z);
        const double angle = 0.5 * pi * fraction;
        const double cs = std::cos(angle), sn = std::sin(angle);
        points(i, 0) = inverse ? z : std::pow(radius * cs, 2) / fraction_var[0];
        points(i, 2) = inverse ? fraction : std::pow(radius * sn, 2) / fraction_var[1];
        log_density[i] = -0.5 * (std::log(2 * pi) + z * z) -
            std::log(2 * pi * scale) + std::log(cs * sn) + log_length_density;
    }
    return Rcpp::List::create(Rcpp::_["points"] = points,
                              Rcpp::_["log_density"] = log_density);
}

// [[Rcpp::export]]
Rcpp::NumericMatrix cpp_outer_read_design(int n, int d, int shift_seed) {
    if (n < 1 || d < 1 || d > tulpa::SOBOL_MAX_DIM)
        tulpa::stop("Outer read-design dimensions are outside the Sobol table.");
    Rcpp::NumericMatrix out(n, d);
    tulpa::sobol_points(n, d, out.begin());
    std::mt19937 rng(static_cast<unsigned int>(shift_seed));
    for (int j = 0; j < d; ++j) {
        const double shift = (static_cast<double>(rng()) + 0.5) / 4294967296.0;
        for (int i = 0; i < n; ++i) {
            const double value = out(i, j) + shift;
            out(i, j) = value - std::floor(value);
        }
    }
    return out;
}

// [[Rcpp::export]]
Eigen::SparseMatrix<double> cpp_outer_tensor_partition(Rcpp::List nodes,
    Rcpp::NumericMatrix query, Rcpp::NumericVector mass) {
    using tulpa_outer_spline::Axis;
    using tulpa_outer_spline::TensorCorners;
    const int d = nodes.size();
    if (query.ncol() != d || mass.size() != query.nrow() || d < 1)
        tulpa::stop("Outer partition dimensions are inconsistent.");
    std::vector<Axis> axes;
    int total = 1;
    for (int j = 0; j < d; ++j) {
        axes.emplace_back(Rcpp::as<Rcpp::NumericVector>(nodes[j]), false);
        if (axes.back().x.size() > static_cast<std::size_t>(std::numeric_limits<int>::max() / total))
            tulpa::stop("Outer partition exceeds sparse matrix index capacity.");
        total *= axes.back().x.size();
    }
    std::vector<Eigen::Triplet<double>> entries;
    const TensorCorners layout(axes);
    const std::size_t corners = layout.offset.size();
    entries.reserve(static_cast<std::size_t>(query.nrow()) * corners);
    std::vector<int> first(d);
    std::vector<std::array<double, 4>> weights(d);
    for (int i = 0; i < query.nrow(); ++i) {
        if (!std::isfinite(mass[i]) || mass[i] < 0)
            tulpa::stop("Outer partition masses must be finite and nonnegative.");
        for (int j = 0; j < d; ++j) {
            if (!std::isfinite(query(i, j))) tulpa::stop("Outer partition queries must be finite.");
            first[j] = axes[j].basis(query(i, j), weights[j]);
        }
        std::size_t base = 0;
        for (int j = 0; j < d; ++j) base += first[j] * layout.stride[j];
        for (std::size_t corner = 0; corner < corners; ++corner) {
            double weight = mass[i];
            for (int j = 0; j < d; ++j) {
                const int at = layout.digit[corner * d + j];
                weight *= weights[j][at];
            }
            if (weight > 0) entries.emplace_back(i, base + layout.offset[corner], weight);
        }
    }
    Eigen::SparseMatrix<double> out(query.nrow(), total);
    out.setFromTriplets(entries.begin(), entries.end());
    out.makeCompressed();
    return out;
}

// [[Rcpp::export]]
Eigen::SparseMatrix<double> cpp_outer_nearest_partition(Rcpp::NumericMatrix points,
    Rcpp::NumericMatrix query, Rcpp::NumericVector mass) {
    const int n = points.nrow(), d = points.ncol();
    if (n < 1 || d < 1 || query.ncol() != d || mass.size() != query.nrow())
        tulpa::stop("Outer partition dimensions are inconsistent.");
    for (double value : points) if (!std::isfinite(value))
        tulpa::stop("Outer partition points must be finite.");
    for (double value : query) if (!std::isfinite(value))
        tulpa::stop("Outer partition queries must be finite.");
    struct Node { int point, left, right; };
    std::vector<Node> tree;
    tree.reserve(n);
    std::vector<double> lower(static_cast<std::size_t>(n) * d);
    std::vector<double> upper(lower.size());
    std::vector<int> order(n);
    for (int i = 0; i < n; ++i) order[i] = i;
    std::function<int(int, int)> build = [&](int lo, int hi) -> int {
        if (lo >= hi) return -1;
        const int at = tree.size(), middle = (lo + hi) / 2;
        tree.push_back({0, -1, -1});
        int axis = 0;
        double spread = -1;
        for (int j = 0; j < d; ++j) {
            const std::size_t offset = static_cast<std::size_t>(at) * d + j;
            lower[offset] = upper[offset] = points(order[lo], j);
            for (int k = lo + 1; k < hi; ++k) {
                lower[offset] = std::min(lower[offset], points(order[k], j));
                upper[offset] = std::max(upper[offset], points(order[k], j));
            }
            const double width = upper[offset] - lower[offset];
            if (width > spread) { spread = width; axis = j; }
        }
        std::nth_element(order.begin() + lo, order.begin() + middle, order.begin() + hi,
            [&](int a, int b) { return points(a, axis) < points(b, axis) ||
                (points(a, axis) == points(b, axis) && a < b); });
        tree[at].point = order[middle];
        const int left = build(lo, middle);
        const int right = build(middle + 1, hi);
        tree[at].left = left;
        tree[at].right = right;
        return at;
    };
    build(0, n);
    std::vector<Eigen::Triplet<double>> entries;
    entries.reserve(query.nrow());
    for (int i = 0; i < query.nrow(); ++i) {
        if (!std::isfinite(mass[i]) || mass[i] < 0)
            tulpa::stop("Outer partition masses must be finite and nonnegative.");
        int best = 0;
        double distance = std::numeric_limits<double>::infinity();
        auto box_distance = [&](int at) {
            if (at < 0) return std::numeric_limits<double>::infinity();
            double square = 0;
            for (int j = 0; j < d; ++j) {
                const std::size_t offset = static_cast<std::size_t>(at) * d + j;
                const double delta = std::max({lower[offset] - query(i, j),
                    query(i, j) - upper[offset], 0.0});
                square += delta * delta;
            }
            return square;
        };
        auto visit = [&](auto&& self, int at) -> void {
            if (at < 0) return;
            const auto& node = tree[at];
            double square = 0;
            for (int j = 0; j < d; ++j) {
                const double difference = query(i, j) - points(node.point, j);
                square += difference * difference;
            }
            if (square < distance || (square == distance && node.point < best)) {
                distance = square; best = node.point;
            }
            int first = node.left, second = node.right;
            double first_bound = box_distance(first), second_bound = box_distance(second);
            if (first_bound > second_bound) {
                std::swap(first, second); std::swap(first_bound, second_bound);
            }
            if (first >= 0 && first_bound <= distance) self(self, first);
            if (second >= 0 && second_bound <= distance) self(self, second);
        };
        visit(visit, 0);
        if (mass[i] > 0) entries.emplace_back(i, best, mass[i]);
    }
    Eigen::SparseMatrix<double> out(query.nrow(), n);
    out.setFromTriplets(entries.begin(), entries.end());
    out.makeCompressed();
    return out;
}

// [[Rcpp::export]]
Rcpp::NumericMatrix cpp_outer_tensor_interpolate(Rcpp::List nodes,
    Rcpp::NumericMatrix values, Rcpp::NumericMatrix query, bool cubic = true) {
    using tulpa_outer_spline::Axis;
    using tulpa_outer_spline::TensorCorners;
    const int d = nodes.size(), fields = values.ncol();
    if (query.ncol() != d || d == 0) tulpa::stop("Spline query dimensions differ from its axes.");
    std::vector<Axis> axes;
    std::size_t total = 1;
    for (int j = 0; j < d; ++j) {
        axes.emplace_back(Rcpp::as<Rcpp::NumericVector>(nodes[j]), cubic);
        if (axes.back().x.size() > static_cast<std::size_t>(values.nrow()) / total)
            tulpa::stop("Spline values must cover the full tensor in axis order.");
        total *= axes.back().x.size();
    }
    if (total != static_cast<std::size_t>(values.nrow()))
        tulpa::stop("Spline values must cover the full tensor in axis order.");
    const Eigen::MatrixXd coefficients =
        tulpa_outer_spline::coefficients(axes, values).transpose();
    Rcpp::NumericMatrix out(query.nrow(), fields);
    tulpa_outer_spline::accumulate(axes, coefficients, query, out);
    return out;
}
