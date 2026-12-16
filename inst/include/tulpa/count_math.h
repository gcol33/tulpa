#ifndef TULPA_COUNT_MATH_H
#define TULPA_COUNT_MATH_H

#include "device_math.h"
#include "precision_math.h"

namespace tulpa {
namespace math {

struct CountScalarMath {
  TULPA_HD static double value(double x) { return x; }
  TULPA_HD static double log(double x) { return std::log(x); }
  TULPA_HD static double log1p(double x) { return std::log1p(x); }
  TULPA_HD static double log1pmx(double x) { return tulpa::math::log1pmx(x); }
  TULPA_HD static double lgamma(double x) { return std::lgamma(x); }
  TULPA_HD static double exp(double x) { return std::exp(clamp_exp_arg(x)); }
  TULPA_HD static double softplus(double x) {
    return (x > 0 ? x : 0)+std::log1p(std::exp(-std::abs(x)));
  }
  TULPA_HD static double log1m_exp(double a) {
    return a < 0.6931471805599453 ? std::log(-std::expm1(-a))
                                 : std::log1p(-std::exp(-a));
  }
};

template <typename T>
TULPA_HD inline T count_stirling_remainder(const T& x) {
  const T inv=T(1)/x, inv2=inv*inv;
  return inv*(T(1.0/12) + inv2*(T(-1.0/360) + inv2*T(1.0/1260)));
}

// log Gamma(phi + y) - log Gamma(phi), using the finite recurrence for small
// counts and the Stirling difference at large phi. The omitted Stirling term
// is bounded by 1 / (1680 phi^7) on the asymptotic branch.
template <typename T, class Math = CountScalarMath>
TULPA_HD inline T lgamma_ratio_count(int y, const T& phi) {
  if (y <= 32) {
    T sum(0.0);
    for (int j = 0; j < y; ++j) sum = sum + Math::log(phi + T(j));
    return sum;
  }
  if (Math::value(phi) < 1e3) return Math::lgamma(phi + T(y)) - Math::lgamma(phi);
  const T yy(y), l1 = Math::log1p(yy / phi);
  return phi * l1 - yy + yy * (Math::log(phi) + l1) - T(0.5) * l1
       + count_stirling_remainder(phi + yy) - count_stirling_remainder(phi);
}

// The rising factorial with its y log(phi) term removed analytically.
template <typename T, class Math = CountScalarMath>
TULPA_HD inline T lgamma_ratio_count_correction(int y, const T& phi) {
  if (y <= 32) {
    T sum(0.0);
    for (int j=1; j<y; ++j) sum = sum + Math::log1p(T(j)/phi);
    return sum;
  }
  if (Math::value(phi) < 1e3)
    return lgamma_ratio_count<T,Math>(y,phi) - T(y)*Math::log(phi);
  const T yy(y), t=yy/phi, l1=Math::log1p(t);
  return -phi*Math::log1pmx(t) + (yy-T(.5))*l1 + count_stirling_remainder(phi+yy)-count_stirling_remainder(phi);
}

template <typename T, class Math = CountScalarMath>
TULPA_HD inline T beta_binomial_log_pmf(int y, int n, const T& p, const T& q, const T& phi,
                               double log_choose) {
  if (Math::value(p) == 0.0 || Math::value(q) == 0.0) {
    const bool certain = Math::value(p) == 0.0 ? y == 0 : y == n;
    return T(certain ? 0.0 : -std::numeric_limits<double>::infinity());
  }
  return T(log_choose) + T(y)*Math::log(p) + T(n-y)*Math::log(q)
      + lgamma_ratio_count_correction<T,Math>(y,p*phi)
      + lgamma_ratio_count_correction<T,Math>(n-y,q*phi)
      - lgamma_ratio_count_correction<T,Math>(n,phi);
}

// psi^(k)(phi + y) - psi^(k)(phi). Each asymptotic power difference is
// phi^-q expm1(-q log1p(y / phi)), preserving its small relative increment.
TULPA_HD inline double polygamma_count_asymptotic(int k, int y, double phi, bool centered = false) {
  double factorial=1;
  for (int i=2; i<=k; ++i) factorial*=i;
  const double sign=k%2==0 ? 1 : -1;
  double sum=0;
  const double L = std::log1p(y / phi);
  auto power_difference = [&](int q) {
    return std::pow(phi, -q) * std::expm1(-q * L);
  };
  if (k == 0) sum += centered ? -log1pmx(y/phi) : L;
  else sum -= sign * (factorial / k) * power_difference(k);
  static const double coef[] = {-0.5, -1.0 / 12.0, 1.0 / 120.0, -1.0 / 252.0,
      1.0 / 240.0, -1.0 / 132.0, 691.0 / 32760.0, -1.0 / 12.0};
  static const int power[] = {1, 2, 4, 6, 8, 10, 12, 14};
  for (int t = 0; t < 8; ++t) {
    double rising = 1.0;
    for (int i = 0; i < k; ++i) rising *= power[t] + i;
    sum += coef[t] * sign * rising * power_difference(power[t] + k);
  }
  return sum;
}

TULPA_HD inline double polygamma_rising_difference(int k, int y, double phi) {
  double factorial = 1.0;
  for (int i = 2; i <= k; ++i) factorial *= i;
  const double sign = k % 2 == 0 ? 1.0 : -1.0;
  double sum = 0.0;
  if (y <= 32) {
    for (int j = 0; j < y; ++j) sum += sign * factorial / std::pow(phi + j, k + 1);
    return sum;
  }
  while (phi < 10.0 && y > 0) {
    sum += sign * factorial / std::pow(phi, k + 1);
    phi += 1.0;
    --y;
  }
  return sum + polygamma_count_asymptotic(k,y,phi);
}

// d/dphi of the rising correction; its y/phi term is cancelled before rounding.
TULPA_HD inline double rising_correction_derivative(int y, double phi) {
  if (y <= 32) {
    double out=0;
    for(int j=1; j<y; ++j) out -= (j/phi)/(phi+j);
    return out;
  }
  if(phi < 1e3) return polygamma_rising_difference(0,y,phi)-y/phi;
  return polygamma_count_asymptotic(0,y,phi,true);
}

TULPA_HD inline double beta_binomial_phi_derivative(int y, int n, double p, double q, double phi) {
  return p*rising_correction_derivative(y,p*phi)
       + q*rising_correction_derivative(n-y,q*phi)-rising_correction_derivative(n,phi);
}

template <typename T, class Math = CountScalarMath>
TULPA_HD inline T negbin_log_p0(const T& mu, const T& phi) {
  return -phi * Math::log1p(mu / phi);
}

template <typename T, class Math = CountScalarMath>
TULPA_HD inline T negbin_log_kernel(double y, const T& eta, const T& log_phi) {
  const T phi = Math::exp(log_phi), s = Math::softplus(eta-log_phi);
  return T(y)*(eta-log_phi-s)-phi*s;
}

// The two logistic tails are formed separately to retain small curvature.
TULPA_HD static inline void count_logistic_tails(double x, double& p, double& q) {
  const double e = std::exp(-std::abs(x));
  p = x >= 0 ? 1/(1+e) : e/(1+e);
  q = x >= 0 ? e/(1+e) : 1/(1+e);
}

TULPA_HD static inline void negbin_log_score_info(
    double y, double eta, double phi, double& score, double& info) {
  double p, q;
  count_logistic_tails(eta - std::log(phi), p, q);
  score = y*q-phi*p;
  info = y*p*q+phi*p*q;
}

TULPA_HD static inline double negbin_info_derivative(
    double y, double eta, double phi, int order) {
  double p, q;
  count_logistic_tails(eta - std::log(phi), p, q);
  const double info = y*p*q+phi*p*q;
  return info*(order == 1 ? q-p : (q-p)*(q-p)-2*p*q);
}

template <typename T, class Math = CountScalarMath>
TULPA_HD inline T count_truncation_log_mass(const T& eta, double phi, bool poisson) {
  const T mu = Math::exp(eta);
  const T x = poisson ? T(0) : Math::exp(eta-T(std::log(phi)));
  if (Math::value(mu) < 1e-5 && Math::value(x) < 1e-5)
    return eta-(mu+x)*T(0.5)+(mu+x)*(mu+T(5)*x)*T(1.0/24);
  const T a = poisson ? mu : T(phi)*Math::softplus(eta-T(std::log(phi)));
  return Math::log1m_exp(a);
}

struct CountTruncation {
  double log_p, dlog_p, d2log_p, d3log_p;
  double weight, weight_deta, weight_deta2;
};

// Derivatives of log P(Y > 0) and the truncated count working weight.
TULPA_HD static inline CountTruncation count_truncation(
    double eta, double phi, bool poisson) {
  CountTruncation t;
  t.log_p = count_truncation_log_mass(eta, phi, poisson);
  const double mu = std::exp(eta);
  const double x = poisson ? 0.0 : std::exp(eta - std::log(phi));
  if (mu < 1e-5 && x < 1e-5) {
    // The series avoids subtracting two quantities tending to one. Its
    // omitted terms are cubic in mu and mu/phi.
    const double a = (mu + x)/2;
    const double b = (mu + x)*(mu + 5*x)/24;
    const double c = (mu + x)*(mu - 4*x)/6;
    t.dlog_p = 1 - a + 2*b;
    t.d2log_p = -a + 4*b;
    t.d3log_p = -a + 8*b;
    t.weight = a + c;
    t.weight_deta = a + 2*c;
    t.weight_deta2 = a + 4*c;
    return t;
  }
  double a, da, d2a, d3a;
  if (poisson) {
    a = da = d2a = d3a = mu;
  } else {
    const double z = eta - std::log(phi);
    double p, q;
    count_logistic_tails(z, p, q);
    a = phi*CountScalarMath::softplus(z);
    da = phi*p; d2a = da*q; d3a = d2a*(q-p);
  }
  const double mass = -std::expm1(-a), q = std::exp(-a);
  const double b = da/mass, c = d2a/mass, d = d3a/mass;
  const double z = q*b, b1 = c-z*b, z1 = q*b1-z*da;
  const double b2 = d-z*c-z1*b-z*b1;
  const double z2 = q*b2-q*da*b1-z1*da-z*d2a;
  t.dlog_p = z; t.d2log_p = z1; t.d3log_p = z2;
  t.weight = b*(1-z);
  t.weight_deta = b1*(1-z)-b*z1;
  t.weight_deta2 = b2*(1-z)-2*b1*z1-b*z2;
  return t;
}

template <typename T, class Math = CountScalarMath>
TULPA_HD inline T negbin_log_pmf_log(int y, const T& eta, const T& log_phi,
                                    const T& log_factorial) {
  const T phi = Math::exp(log_phi);
  return lgamma_ratio_count<T,Math>(y,phi)-log_factorial
       + negbin_log_kernel<T,Math>(y,eta,log_phi);
}

// The count normalizer can arrive from a per-count lookup table.
template <typename T, class Math = CountScalarMath>
TULPA_HD inline T negbin_log_pmf(int y, const T& mu, const T& phi, const T& rising, double log_factorial) {
  if (y == 0) return negbin_log_p0<T, Math>(mu, phi);
  const T s = Math::log1p(mu / phi);
  return rising - T(log_factorial) + T(y) * (Math::log(mu) - Math::log(phi) - s) - phi * s;
}

template <typename T, class Math = CountScalarMath>
TULPA_HD inline T negbin_log_pmf(int y, const T& mu, const T& phi) {
  return negbin_log_pmf<T, Math>(y, mu, phi, lgamma_ratio_count<T, Math>(y, phi), std::lgamma(y + 1.0));
}

TULPA_HD inline double negbin_size_score(int y, double mu, double phi, double digamma_difference) {
  return digamma_difference - std::log1p(mu / phi) + (mu - y) / (phi + mu);
}

TULPA_HD inline double negbin_size_score(int y, double mu, double phi) {
  return negbin_size_score(y, mu, phi, polygamma_rising_difference(0, y, phi));
}

}  // namespace math
}  // namespace tulpa

#endif
