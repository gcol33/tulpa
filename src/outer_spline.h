#ifndef TULPA_OUTER_SPLINE_H
#define TULPA_OUTER_SPLINE_H

#include <RcppEigen.h>
#include "tulpa_stop.h"
#include <algorithm>
#include <array>
#include <vector>
#include <utility>

namespace tulpa_outer_spline {

struct Axis {
    std::vector<double> x, knots;
    int degree;

    Axis(Rcpp::NumericVector nodes, bool cubic) : x(nodes.begin(), nodes.end()),
        degree(nodes.size() == 1 ? 0 : (cubic && nodes.size() >= 4 ? 3 : 1)) {
        if (x.empty() || !std::is_sorted(x.begin(), x.end()) ||
            std::adjacent_find(x.begin(), x.end()) != x.end())
            tulpa::stop("Spline axes require distinct increasing nodes.");
        for (double value : x) if (!std::isfinite(value))
            tulpa::stop("Spline axes must be finite.");
        knots.assign(degree + 1, x.front());
        if (degree == 3) {
            for (std::size_t j = 2; j + 2 < x.size(); ++j) knots.push_back(x[j]);
        } else {
            for (std::size_t j = 1; j + 1 < x.size(); ++j) knots.push_back(x[j]);
        }
        knots.insert(knots.end(), degree + 1, x.back());
    }

    Axis(std::vector<double> values, int polynomial_degree) : knots(std::move(values)),
        degree(polynomial_degree) {
        x.resize(knots.size() - degree - 1);
        for (std::size_t i = 0; i < x.size(); ++i) {
            x[i] = 0;
            for (int j = 1; j <= degree; ++j) x[i] += knots[i + j] / degree;
        }
        if (degree) { x.front() = knots.front(); x.back() = knots.back(); }
    }

    // The polar form (blossom) of the polynomial piece on knot interval `span`:
    // the weights of the `degree + 1` coefficients of that piece at the
    // arguments `argument[0..degree)`. Equal arguments give the B-spline basis
    // at that value; consecutive knots of a finer basis give a coefficient of
    // the same spline in that basis.
    std::array<double, 4> blossom(const double* argument, int span) const {
        std::array<double, 4> weights{};
        weights[0] = 1;
        for (int j = 1; j <= degree; ++j) {
            const double value = argument[j - 1];
            double saved = 0;
            for (int r = 0; r < j; ++r) {
                const double left = value - knots[span + 1 - (j - r)];
                const double right = knots[span + r + 1] - value;
                const double t = weights[r] / (right + left);
                weights[r] = saved + right * t;
                saved = left * t;
            }
            weights[j] = saved;
        }
        return weights;
    }

    // The nonempty knot interval holding `value`, which lies in the axis range.
    int interval(double value) const {
        const int span = static_cast<int>(std::upper_bound(knots.begin(), knots.end(), value) -
                                          knots.begin()) - 1;
        return std::max(degree, std::min(static_cast<int>(x.size()) - 1, span));
    }

    int basis(double value, std::array<double, 4>& weights) const {
        if (degree == 0) {
            weights.fill(0);
            weights[0] = 1;
            return 0;
        }
        value = std::max(x.front(), std::min(x.back(), value));
        const int span = interval(value);
        const std::array<double, 3> argument{value, value, value};
        weights = blossom(argument.data(), span);
        return span - degree;
    }
};

struct TensorCorners {
    std::vector<std::size_t> stride, offset;
    std::vector<unsigned char> digit;

    explicit TensorCorners(const std::vector<Axis>& axes) {
        std::size_t total = 1, corners = 1;
        for (const auto& axis : axes) {
            stride.push_back(total);
            total *= axis.x.size();
            corners *= axis.degree + 1;
        }
        offset.assign(corners, 0);
        digit.resize(corners * axes.size());
        for (std::size_t c = 0; c < corners; ++c) {
            std::size_t digits = c;
            for (std::size_t j = 0; j < axes.size(); ++j) {
                const int radix = axes[j].degree + 1, at = digits % radix;
                digits /= radix;
                digit[c * axes.size() + j] = static_cast<unsigned char>(at);
                offset[c] += at * stride[j];
            }
        }
    }
};

inline Eigen::MatrixXd collocation(const Axis& axis, const std::vector<double>& points) {
    Eigen::MatrixXd matrix = Eigen::MatrixXd::Zero(points.size(), axis.x.size());
    for (std::size_t i = 0; i < points.size(); ++i) {
        std::array<double, 4> weights;
        const int first = axis.basis(points[i], weights);
        for (int j = 0; j <= axis.degree; ++j) matrix(i, first + j) = weights[j];
    }
    return matrix;
}

template<typename Operation>
inline Eigen::MatrixXd transform_axis(const Eigen::MatrixXd& values,
    const std::vector<std::size_t>& sizes, int axis, Operation operation) {
    const std::size_t total = values.rows(), n = sizes[axis], lines = total / n;
    const int fields = values.cols();
    std::size_t step = 1;
    for (int j = 0; j < axis; ++j) step *= sizes[j];
    const std::size_t block = step * n;
    Eigen::MatrixXd rhs(n, lines * fields);
    for (int f = 0; f < fields; ++f) {
        std::size_t line = 0;
        for (std::size_t outer = 0; outer < total; outer += block)
            for (std::size_t offset = 0; offset < step; ++offset, ++line)
                for (std::size_t r = 0; r < n; ++r)
                    rhs(r, line + lines * f) = values(outer + offset + r * step, f);
    }
    Eigen::MatrixXd fitted = operation(rhs);
    const std::size_t out_n = fitted.rows(), out_block = step * out_n;
    Eigen::MatrixXd output(lines * out_n, fields);
    for (int f = 0; f < fields; ++f) {
        std::size_t line = 0, out_outer = 0;
        for (std::size_t outer = 0; outer < total; outer += block, out_outer += out_block)
            for (std::size_t offset = 0; offset < step; ++offset, ++line)
                for (std::size_t r = 0; r < out_n; ++r)
                    output(out_outer + offset + r * step, f) = fitted(r, line + lines * f);
    }
    return output;
}

inline Eigen::MatrixXd coefficients(const std::vector<Axis>& axes, Eigen::MatrixXd output) {
    if (!output.allFinite()) tulpa::stop("Spline values must be finite.");
    std::vector<std::size_t> sizes;
    for (const auto& axis : axes) sizes.push_back(axis.x.size());
    for (std::size_t j = 0; j < axes.size(); ++j) {
        if (axes[j].degree <= 1) continue;
        const Eigen::MatrixXd matrix = collocation(axes[j], axes[j].x);
        output = transform_axis(output, sizes, j, [&](const Eigen::MatrixXd& rhs) {
            return matrix.partialPivLu().solve(rhs).eval();
        });
    }
    return output;
}

inline Eigen::MatrixXd coefficients(const std::vector<Axis>& axes,
                                      const Rcpp::NumericMatrix& values) {
    return coefficients(axes, Eigen::MatrixXd(Eigen::Map<const Eigen::MatrixXd>(
        values.begin(), values.nrow(), values.ncol())));
}

// Add the splines' values at `query` to `output`. `coefficients` holds one row
// per field and one column per tensor cell, first axis fastest, so a query reads
// its cells along the first axis and their fields from consecutive memory.
inline void accumulate(const std::vector<Axis>& axes, const Eigen::MatrixXd& coefficients,
    const Rcpp::NumericMatrix& query, Rcpp::NumericMatrix& output) {
    const int d = axes.size(), fields = coefficients.rows(), run = axes[0].degree + 1;
    const TensorCorners layout(axes);
    std::vector<int> first(d);
    std::vector<double> value(fields);
    std::vector<std::array<double, 4>> weights(d);
    for (int i = 0; i < query.nrow(); ++i) {
        if (i % 4096 == 0) Rcpp::checkUserInterrupt();
        for (int j = 0; j < d; ++j) {
            if (!std::isfinite(query(i, j))) tulpa::stop("Spline queries must be finite.");
            first[j] = axes[j].basis(query(i, j), weights[j]);
        }
        std::size_t base = 0;
        for (int j = 0; j < d; ++j) base += first[j] * layout.stride[j];
        std::fill(value.begin(), value.end(), 0.0);
        for (std::size_t corner = 0; corner < layout.offset.size(); corner += run) {
            double tail = 1;
            for (int j = 1; j < d; ++j) tail *= weights[j][layout.digit[corner * d + j]];
            if (tail == 0) continue;
            const double* cell = coefficients.data() + fields * (base + layout.offset[corner]);
            for (int k = 0; k < run; ++k, cell += fields) {
                const double weight = weights[0][k] * tail;
                for (int f = 0; f < fields; ++f) value[f] += weight * cell[f];
            }
        }
        for (int f = 0; f < fields; ++f) output(i, f) += value[f];
    }
}

}
#endif
