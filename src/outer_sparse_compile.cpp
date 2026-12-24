#include <RcppEigen.h>
#include "tulpa_stop.h"
#include <array>
#include <map>
#include <set>
#include <limits>
#include "outer_spline.h"

namespace tulpa_outer_compile {

using tulpa_outer_spline::Axis;

struct Term {
    std::vector<int> index;
    std::vector<Axis> axes;
    Rcpp::IntegerVector rows;
    double coefficient;

    explicit Term(Rcpp::List entry) : index(Rcpp::as<std::vector<int>>(entry["index"])),
        rows(entry["rows"]), coefficient(Rcpp::as<double>(entry["coefficient"])) {
        Rcpp::List nodes = entry["nodes"];
        for (int j = 0; j < nodes.size(); ++j) axes.emplace_back(Rcpp::NumericVector(nodes[j]), true);
        if (index.size() != axes.size() || !std::isfinite(coefficient))
            tulpa::stop("Sparse spline terms have inconsistent dimensions.");
        std::size_t size = 1;
        for (const auto& axis : axes) size *= axis.x.size();
        if (size != static_cast<std::size_t>(rows.size()))
            tulpa::stop("Sparse spline rows must cover their tensor.");
    }
};

inline Axis common_axis(const std::vector<Term>& terms, const std::vector<int>& members, int j) {
    int degree = 0;
    double lower = std::numeric_limits<double>::infinity(), upper = -lower;
    for (int member : members) {
        const auto& axis = terms[member].axes[j];
        degree = std::max(degree, axis.degree);
        if (axis.degree) {
            lower = std::min(lower, axis.x.front());
            upper = std::max(upper, axis.x.back());
        }
    }
    if (!degree) return terms[members.front()].axes[j];
    std::map<double, int> multiplicity;
    auto insert = [&](double value, int count) {
        if (value > lower && value < upper)
            multiplicity[value] = std::max(multiplicity[value], count);
    };
    for (int member : members) {
        const auto& axis = terms[member].axes[j];
        if (!axis.degree) continue;
        insert(axis.x.front(), degree);
        insert(axis.x.back(), degree);
        for (std::size_t k = axis.degree + 1; k + axis.degree + 1 < axis.knots.size();) {
            const double value = axis.knots[k];
            std::size_t next = k + 1;
            while (next < axis.knots.size() && axis.knots[next] == value) ++next;
            insert(value, next - k + degree - axis.degree);
            k = next;
        }
    }
    std::vector<double> knots(degree + 1, lower);
    for (const auto& item : multiplicity) knots.insert(knots.end(), item.second, item.first);
    knots.insert(knots.end(), degree + 1, upper);
    return Axis(std::move(knots), degree);
}

// The coefficients of a spline on `fine` as combinations of its coefficients on
// `coarse`, whose spline space `fine` contains and which is constant beyond its
// own range. Row i combines the coarse coefficients first[i] .. first[i] + width - 1.
struct Refinement {
    int width;
    std::vector<int> first;
    std::vector<std::array<double, 4>> weights;

    Refinement(const Axis& coarse, const Axis& fine) : width(coarse.degree + 1),
        first(fine.x.size(), 0), weights(fine.x.size()) {
        const int last = static_cast<int>(coarse.x.size()) - width;
        for (std::size_t i = 0; i < fine.x.size(); ++i) {
            weights[i].fill(0);
            if (!coarse.degree) { weights[i][0] = 1; continue; }
            // Coefficient i of a spline is the blossom of any of its pieces in
            // the support of basis function i, at that function's inner knots.
            std::size_t piece = i;
            for (std::size_t m = i; m <= i + fine.degree; ++m)
                if (fine.knots[m] < fine.knots[m + 1] &&
                    (fine.knots[m] <= fine.x[i] || fine.knots[piece] == fine.knots[piece + 1]))
                    piece = m;
            const double middle = (fine.knots[piece] + fine.knots[piece + 1]) / 2;
            if (middle < coarse.x.front()) { weights[i][0] = 1; continue; }
            if (middle > coarse.x.back()) {
                first[i] = last;
                weights[i][coarse.degree] = 1;
                continue;
            }
            const int span = coarse.interval(middle);
            const double* argument = &fine.knots[i + 1];
            first[i] = span - coarse.degree;
            if (coarse.degree == fine.degree) {
                weights[i] = coarse.blossom(argument, span);
            } else {
                // A linear piece raised to degree q has the mean of its values
                // at the q arguments as its blossom.
                for (int k = 0; k < fine.degree; ++k) {
                    const auto at = coarse.blossom(argument + k, span);
                    for (int c = 0; c < width; ++c) weights[i][c] += at[c] / fine.degree;
                }
            }
        }
    }
};

// Coefficients of one tensor: a row per field, a column per cell, first axis fastest.
struct Chunk { std::vector<int> index; std::vector<std::size_t> sizes; Eigen::MatrixXd values; };

// Add `chunk`, refined along `axis`, to `target` of the refined size.
inline void refine_axis(const Chunk& chunk, int axis, const Refinement& refinement,
    Eigen::MatrixXd& target) {
    const std::size_t n = chunk.sizes[axis], refined = refinement.first.size();
    std::size_t step = chunk.values.rows();
    for (int j = 0; j < axis; ++j) step *= chunk.sizes[j];
    const std::size_t blocks = chunk.values.size() / (step * n);
    for (std::size_t b = 0; b < blocks; ++b) for (std::size_t i = 0; i < refined; ++i) {
        double* out = target.data() + (b * refined + i) * step;
        for (int c = 0; c < refinement.width; ++c) {
            const double weight = refinement.weights[i][c];
            if (weight == 0) continue;
            const double* in = chunk.values.data() + (b * n + refinement.first[i] + c) * step;
            for (std::size_t s = 0; s < step; ++s) out[s] += weight * in[s];
        }
    }
}

struct PlanGroup { std::vector<int> members; std::vector<Axis> axes; };

// Terms agreeing beyond the leading `compiled` axes share one coefficient tensor
// on the common refinement of those axes. `work` counts the multiply-adds per
// field of refining the terms and reading `n_query` points.
struct Plan { int compiled = 0; double cells = 0, work = 0; std::vector<PlanGroup> groups; };

inline double refinement_work(const PlanGroup& group, const std::vector<Term>& terms, int compiled) {
    double work = 0, refined = 1;
    for (int j = 0; j < compiled; ++j) {
        refined *= group.axes[j].x.size();
        std::set<std::vector<int>> chunks;
        for (int member : group.members) {
            const auto& term = terms[member];
            if (!chunks.emplace(term.index.begin() + j, term.index.begin() + compiled).second) continue;
            double cells = refined * (term.axes[j].degree + 1);
            for (std::size_t k = j + 1; k < term.axes.size(); ++k) cells *= term.axes[k].x.size();
            work += cells;
        }
    }
    return work;
}

inline Plan plan(const std::vector<Term>& terms, int compiled, int n_query) {
    const int d = terms.front().axes.size();
    std::map<std::vector<int>, std::vector<int>> membership;
    for (std::size_t i = 0; i < terms.size(); ++i)
        membership[std::vector<int>(terms[i].index.begin() + compiled, terms[i].index.end())].push_back(i);
    Plan result;
    result.compiled = compiled;
    for (const auto& item : membership) {
        PlanGroup group;
        group.members = item.second;
        double cells = 1, corners = 1;
        for (int j = 0; j < d; ++j) {
            group.axes.push_back(j < compiled ? common_axis(terms, group.members, j) :
                terms[group.members.front()].axes[j]);
            cells *= group.axes.back().x.size();
            corners *= group.axes.back().degree + 1;
        }
        result.cells += cells;
        result.work += corners * n_query + refinement_work(group, terms, compiled);
        result.groups.push_back(std::move(group));
    }
    return result;
}

struct Group { std::vector<Axis> axes; Eigen::MatrixXd coefficients; };
struct Spline { int d = 0, fields = 0, compiled = 0; double cells = 0; Eigen::VectorXd offset; std::vector<Group> groups; };

inline Group compile_group(const PlanGroup& group, const std::vector<Term>& terms,
    const Rcpp::NumericMatrix& values, const Eigen::VectorXd& center, int compiled) {
    const int fields = values.ncol();
    std::vector<Chunk> chunks;
    for (int member : group.members) {
        const auto& term = terms[member];
        Chunk chunk;
        chunk.index = term.index;
        for (const auto& axis : term.axes) chunk.sizes.push_back(axis.x.size());
        Eigen::MatrixXd nodal(term.rows.size(), fields);
        for (int f = 0; f < fields; ++f) for (int i = 0; i < term.rows.size(); ++i) {
            const int row = term.rows[i] - 1;
            if (row < 0 || row >= values.nrow() || !std::isfinite(values(row, f)))
                tulpa::stop("Sparse spline rows and values must be finite and valid.");
            nodal(i, f) = (values(row, f) - center[f]) * term.coefficient;
        }
        chunk.values = tulpa_outer_spline::coefficients(term.axes, std::move(nodal)).transpose();
        chunks.push_back(std::move(chunk));
    }
    for (int j = 0; j < compiled; ++j) {
        const auto& common = group.axes[j];
        std::map<int, Refinement> refinements;
        for (int member : group.members)
            refinements.try_emplace(terms[member].index[j], terms[member].axes[j], common);
        std::map<std::vector<int>, Chunk> merged;
        for (auto& chunk : chunks) {
            Rcpp::checkUserInterrupt();
            auto& target = merged[std::vector<int>(chunk.index.begin() + j + 1,
                                                   chunk.index.begin() + compiled)];
            if (target.index.empty()) {
                target.index = chunk.index;
                target.sizes = chunk.sizes;
                target.sizes[j] = common.x.size();
                target.values = Eigen::MatrixXd::Zero(fields,
                    chunk.values.cols() / chunk.sizes[j] * common.x.size());
            }
            refine_axis(chunk, j, refinements.at(chunk.index[j]), target.values);
            chunk.values.resize(0, 0);
        }
        chunks.clear();
        for (auto& item : merged) chunks.push_back(std::move(item.second));
    }
    Chunk chunk = std::move(chunks.front());
    for (std::size_t i = 1; i < chunks.size(); ++i) chunk.values += chunks[i].values;
    return Group{group.axes, std::move(chunk.values)};
}

}

// [[Rcpp::export]]
Rcpp::List cpp_outer_sparse_compile(Rcpp::List input, Rcpp::NumericMatrix values,
                                      int n_query, SEXP previous = R_NilValue) {
    using namespace tulpa_outer_compile;
    if (!input.size() || !values.nrow() || n_query < 1)
        tulpa::stop("Sparse spline compilation requires terms, values and queries.");
    std::vector<Term> terms;
    for (int i = 0; i < input.size(); ++i) terms.emplace_back(Rcpp::List(input[i]));
    const int d = terms.front().axes.size();
    if (!d) tulpa::stop("Sparse splines require at least one axis.");
    for (const auto& term : terms) if (term.axes.size() != static_cast<std::size_t>(d))
        tulpa::stop("Sparse spline terms have inconsistent dimensions.");
    Plan selected = plan(terms, 0, n_query);
    for (int k = 1; k <= d; ++k) {
        Plan candidate = plan(terms, k, n_query);
        if (candidate.work < selected.work) selected = std::move(candidate);
    }
    Rcpp::XPtr<Spline> spline = previous == R_NilValue ? Rcpp::XPtr<Spline>(new Spline(), true) : Rcpp::XPtr<Spline>(previous);
    spline->groups.clear();
    spline->d = d; spline->fields = values.ncol(); spline->compiled = selected.compiled; spline->cells = selected.cells;
    Eigen::VectorXd center(values.ncol());
    const int center_row = terms.front().rows[0] - 1;
    if (center_row < 0 || center_row >= values.nrow()) tulpa::stop("Sparse spline rows must be valid.");
    for (int f = 0; f < values.ncol(); ++f) center[f] = values(center_row, f);
    double coefficient_sum = 0;
    for (const auto& term : terms) coefficient_sum += term.coefficient;
    spline->offset = coefficient_sum * center;
    for (const auto& group : selected.groups)
        spline->groups.push_back(compile_group(group, terms, values, center, selected.compiled));
    return Rcpp::List::create(Rcpp::Named("pointer") = spline,
        Rcpp::Named("groups") = spline->groups.size(), Rcpp::Named("coefficients") = selected.cells,
        Rcpp::Named("compiled_axes") = selected.compiled, Rcpp::Named("work") = selected.work);
}

// [[Rcpp::export]]
Rcpp::NumericMatrix cpp_outer_sparse_evaluate(SEXP pointer, Rcpp::NumericMatrix query) {
    Rcpp::XPtr<tulpa_outer_compile::Spline> spline(pointer);
    if (query.ncol() != spline->d) tulpa::stop("Sparse spline query dimensions differ from its axes.");
    Rcpp::NumericMatrix output(query.nrow(), spline->fields);
    for (const auto& group : spline->groups)
        tulpa_outer_spline::accumulate(group.axes, group.coefficients, query, output);
    for (int f = 0; f < spline->fields; ++f) for (int i = 0; i < query.nrow(); ++i)
        output(i, f) += spline->offset[f];
    return output;
}

// [[Rcpp::export]]
void cpp_outer_sparse_clear(SEXP pointer) {
    Rcpp::XPtr<tulpa_outer_compile::Spline> spline(pointer);
    spline->groups.clear();
    spline->offset.resize(0);
    spline->d = spline->fields = 0;
}
