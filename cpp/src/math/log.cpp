#include "ccgi/math/log.hpp"

#include <algorithm>
#include <cmath>
#include <string>
#include <vector>

#include "ccgi/util/java_text.hpp"

namespace ccgi::math {

namespace log {

namespace {

constexpr double kBig = 40.0;  // log(e^40)

std::string show(double value) { return util::java_double_to_string(value); }

}  // namespace

double add(double a, double b) {
  double min = 0;
  double max = 0;
  if (a < b) {
    min = a;
    max = b;
  } else {
    min = b;
    max = a;
  }
  if (min == kZero) {
    return max;
  }
  if (max - min > kBig) {
    return max;
  }
  const double result = min + std::log(1 + std::exp(max - min));
  if (result <= max) {
    return max;
  }
  if (std::isnan(result)) {
    throw MathError("NaN: " + show(result));
  }
  return result;
}

double div(double numerator, double denominator) {
  if (std::isnan(numerator) || std::isnan(denominator) || std::isnan(numerator - denominator) ||
      denominator == kZero) {
    throw MathError("Invalid: " + show(numerator) + "\t" + show(denominator));
  }
  return numerator - denominator;
}

double mul(std::span<const double> values) {
  double v = 0.0;
  for (const double d : values) {
    if (d == kZero) {
      return kZero;
    }
    if (std::isnan(d)) {
      throw MathError("NaN: " + show(d));
    }
    v += d;
  }
  return v;
}

double sorted_product(std::span<const double> values) {
  std::vector<double> sorted(values.begin(), values.end());
  // Arrays.sort order: NaN last (and rejected by the multiplication below).
  std::sort(sorted.begin(), sorted.end(), [](double a, double b) {
    return std::isnan(b) ? !std::isnan(a) : a < b;
  });
  double product = kOne;
  for (const double d : sorted) {
    if (d != kZero) {
      product = mul(product, d);
    }
  }
  return product;
}

double mul(double a, double b) {
  const double values[] = {a, b};
  return mul(values);
}

double mul(double a, double b, double c) {
  const double values[] = {a, b, c};
  return mul(values);
}

double mul(double a, double b, double c, double d) {
  const double values[] = {a, b, c, d};
  return mul(values);
}

double subtract(double left, double right) {
  if (equal(left, right)) {
    return kZero;
  }
  if (left - right > kBig || right == kZero) {
    return left;
  }
  if (left < right) {
    throw MathError("Undefined Log for: " + show(left) + " - " + show(right));
  }
  return right + std::log(std::exp(left - right) - 1);
}

double try_subtract(double left, double right) {
  if (left < right) {
    throw MathError("Undefined Log for: " + show(left) + " - " + show(right));
  }
  try {
    return subtract(left, right);
  } catch (const MathError&) {
    return left;
  }
}

double sum(std::span<const double> values) {
  if (values.empty()) {
    throw MathError("Can't sum nothing");
  }
  if (values.size() == 1) {
    return values[0];
  }
  double max = values[0];
  for (const double d : values) {
    if (d > max) {
      max = d;
    }
  }
  if (equal(max, kZero)) {
    return kZero;
  }
  double total = 0.0;
  for (const double d : values) {
    total += std::exp(d - max);
  }
  double result = max + std::log(total);
  if (equal(result, kOne)) {
    result = kOne;
  }
  return result;
}

bool equal(double a, double b) noexcept {
  constexpr double kMaxRelativeError = 0.00000001;
  if (a == b) {
    return true;
  }
  double relative_error = 0;
  if (std::fabs(b) > std::fabs(a)) {
    relative_error = std::fabs((b - a) / b);
  } else {
    relative_error = std::fabs((a - b) / a);
  }
  return relative_error <= kMaxRelativeError;
}

bool is_one(double value) noexcept {
  return (value >= 0 && value < 1E-12) || (value < 0 && (-1 * value) < 1E-12);
}

}  // namespace log

double digamma(double log_x) {
  constexpr double kSmall = 0.00001;
  constexpr double kS3 = 0.08333333333;
  constexpr double kS4 = 0.0083333333333;
  constexpr double kS5 = 0.003968253968;
  constexpr double kLarge = 8.5;
  constexpr double kD = -0.5772156649;

  if (log_x == log::kZero) {
    throw MathError("Invalid input: " + util::java_double_to_string(log_x));
  }
  const double x = std::exp(log_x);
  if (x <= 0.0) {
    return log::kZero;
  }
  double y = x;
  double value = 0.0;
  if (y <= kSmall) {
    return kD - 1.0 / y;
  }
  while (y < kLarge) {
    value -= 1.0 / y;
    y += 1.0;
  }
  double r = 1.0 / y;
  value = value + std::log(y) - 0.5 * r;
  r *= r;
  value -= r * (kS3 - r * (kS4 - r * kS5));
  return value;
}

}  // namespace ccgi::math
