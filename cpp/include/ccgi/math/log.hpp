#pragma once

// Log-space arithmetic of the reference implementation
// (CCGInduction.utils.Math.Log, LogDouble, Sample.digamma, DoubleArray.prod).
// Probabilities are stored as natural logarithms.

#include <limits>
#include <span>
#include <stdexcept>

namespace ccgi::math {

/// Thrown where the Java code throws Log.MathException.
class MathError : public std::runtime_error {
 public:
  using std::runtime_error::runtime_error;
};

namespace log {

inline constexpr double kZero = -std::numeric_limits<double>::infinity();  // log(0)
inline constexpr double kOne = 0.0;                                         // log(1)

/// log(exp(a) + exp(b)). The smaller term is dropped once it is more than
/// e^40 times smaller.
double add(double a, double b);

/// log(exp(numerator) / exp(denominator)); throws on NaN or division by zero.
double div(double numerator, double denominator);

/// log of a product: the sum of the arguments, kZero as soon as one is kZero.
double mul(std::span<const double> values);
double mul(double a, double b);
double mul(double a, double b, double c);
double mul(double a, double b, double c, double d);

/// Product as the likelihood is accumulated (DoubleArray.prod): the values are
/// added in ascending order and log(0) entries are skipped, not propagated.
double sorted_product(std::span<const double> values);

/// log(exp(left) - exp(right)); throws when left < right.
double subtract(double left, double right);

/// Like subtract, but returns left when the subtraction itself fails.
double try_subtract(double left, double right);

/// log of the sum of exp(values); throws on an empty range.
double sum(std::span<const double> values);

/// Equality up to a relative error of 1e-8.
bool equal(double a, double b) noexcept;

/// True when value is within 1e-12 of log(1).
bool is_one(double value) noexcept;

}  // namespace log

/// Running log-space sum (LogDouble).
class LogAccumulator {
 public:
  LogAccumulator() = default;
  explicit LogAccumulator(double initial) : sum_(initial) {}

  void set(double value) noexcept { sum_ = value; }
  void add(double increment) { sum_ = log::add(sum_, increment); }
  void merge(const LogAccumulator& other) { add(other.sum_); }
  void clear() noexcept { sum_ = log::kZero; }
  [[nodiscard]] double value() const noexcept { return sum_; }

 private:
  double sum_ = log::kZero;
};

/// Digamma function of exp(log_x), as used by the variational updates.
double digamma(double log_x);

}  // namespace ccgi::math
