#ifndef TULPA_BILINEAR_FACTOR_H
#define TULPA_BILINEAR_FACTOR_H
#include <vector>
#include <cmath>
#include <tulpa/ad_scalar_math.h>
namespace tulpa { namespace bilinear {
enum class LatentConstraint { SUM_TO_ZERO = 0, FIRST_ZERO = 1 };

inline int n_loadings(int P, int K) {
  int n = 0;
  for (int k = 0; k < K; k++) n += P - k;
  return n;
}


template <typename T>
inline void loadings(const T* theta, int P, int K, std::vector<T>& lam) {
  lam.assign(static_cast<size_t>(P) * K, T(0.0));
  int j = 0;
  for (int k = 0; k < K; k++) {
    for (int p = k; p < P; p++, j++) {
      lam[p * K + k] = (p == k) ? tulpa::math::safe_exp(theta[j]) : theta[j];
    }
  }
}




// Exponential(rate) prior on a scale s = exp(theta), carried on theta with its
// Jacobian: log(rate) + theta - rate * exp(theta).
template <typename T>
inline T exponential_log_scale_log_prior(const T& theta, double rate) {
  return T(std::log(rate)) + theta - T(rate) * tulpa::math::safe_exp(theta);
}

template <typename T>
inline T loadings_log_prior(const T* theta, int P, int K, double rate,
                            double sd_off) {
  T lp = T(0.0);
  int j = 0;
  for (int k = 0; k < K; k++) {
    for (int p = k; p < P; p++, j++) {
      if (p == k) {
        lp = lp + exponential_log_scale_log_prior(theta[j], rate);
      } else {
        lp = lp - T(0.5 / (sd_off * sd_off)) * theta[j] * theta[j];
      }
    }
  }
  return lp;
}


template <typename T>
inline void constrain_scores(const T* raw, int N, int K,
                             LatentConstraint constraint, std::vector<T>& f) {
  f.assign(raw, raw + static_cast<size_t>(N) * K);
  for (int k = 0; k < K; k++) {
    T shift = T(0.0);
    if (constraint == LatentConstraint::SUM_TO_ZERO) {
      for (int i = 0; i < N; i++) shift = shift + f[i * K + k];
      shift = shift / T(static_cast<double>(N));
    } else {
      shift = raw[k];
    }
    for (int i = 0; i < N; i++) f[i * K + k] = f[i * K + k] - shift;
  }
}


template <typename T>
inline T scores_log_prior(const T* raw, int n) {
  T q = T(0.0);
  for (int j = 0; j < n; j++) q = q + raw[j] * raw[j];
  return T(-0.5) * q;
}


// Standard normal prior on the constrained scores `f` (constrain_scores of
// `raw`), with the column level the constraint removes carried by its own
// proper prior. The likelihood reads the scores only through `f`, so the level
// is free of the data and an improper prior on it leaves the posterior
// improper along it. Under SUM_TO_ZERO the level is the column mean m with
// prior N(0, 1 / N), and sum f^2 + N m^2 = sum raw^2; under FIRST_ZERO it is
// the first unit's raw score with prior N(0, 1). Either way the level is a
// priori independent of f, so the posterior of f is the one the N(0, 1) prior
// on the free scores alone defines.
template <typename T>
inline T pinned_scores_log_prior(const T* raw, const std::vector<T>& f, int N,
                                 int K, LatentConstraint constraint) {
  if (constraint == LatentConstraint::SUM_TO_ZERO)
    return scores_log_prior(raw, N * K);
  T q = T(0.0);
  for (size_t j = 0; j < f.size(); j++) q = q + f[j] * f[j];
  for (int k = 0; k < K; k++) q = q + raw[k] * raw[k];
  return T(-0.5) * q;
}

} }
#endif
