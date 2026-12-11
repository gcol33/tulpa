// nuts_select.h
// Progressive selection of a NUTS trajectory's proposal as the trajectory
// doubles: when a span of total weight w_added joins one of weight w_old, the
// proposal either moves into the added span or stays where it is.
//
// The two rules both leave the multinomial target over the trajectory's states
// invariant (Betancourt 2017, "A Conceptual Introduction to Hamiltonian Monte
// Carlo", appendix A.3):
//
//   UNIFORM  P(move) = w_added / (w_old + w_added). An exact multinomial draw
//            over the merged span. Used inside a subtree, where both halves
//            are symmetric and the draw has to be unbiased for the subtree to
//            be a valid proposal on its own.
//   BIASED   P(move) = min(1, w_added / w_old). Used when a completed subtree
//            joins the trajectory built so far: it favours the new half, which
//            lies further from the initial point, so the chain moves further
//            per transition at no extra gradient cost.
//
// Weights are on the log scale throughout.

#ifndef TULPA_NUTS_SELECT_H
#define TULPA_NUTS_SELECT_H

#include <cmath>

namespace tulpa {

enum class SpanSelect { UNIFORM, BIASED };

// Log of the (uncapped) probability that the proposal moves into the added
// span; a value at or above zero is a certain move. `logw_total` is
// log(w_old + w_added), which every caller already holds.
inline double span_select_log_prob(SpanSelect rule, double logw_old,
                                   double logw_added, double logw_total) {
  return logw_added - (rule == SpanSelect::BIASED ? logw_old : logw_total);
}

// The same probability in [0, 1]. A span with no finite weight (every state
// divergent) is never moved into.
inline double span_select_prob(SpanSelect rule, double logw_old,
                               double logw_added, double logw_total) {
  const double lp = span_select_log_prob(rule, logw_old, logw_added, logw_total);
  if (lp >= 0.0) return 1.0;
  const double prob = std::exp(lp);
  return std::isfinite(prob) ? prob : 0.0;
}

}  // namespace tulpa

#endif  // TULPA_NUTS_SELECT_H
