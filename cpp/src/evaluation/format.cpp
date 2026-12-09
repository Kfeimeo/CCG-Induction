#include <charconv>
#include <cmath>

#include "detail.hpp"

namespace ccgi::evaluation::detail {

std::string fixed(double value, int precision) {
  if (std::isnan(value)) {
    return "NaN";
  }
  if (std::isinf(value)) {
    return value > 0 ? "Infinity" : "-Infinity";
  }
  // The shortest digits: d.ddde[+-]xx
  char buffer[64];
  const auto end = std::to_chars(buffer, buffer + sizeof buffer, std::abs(value), std::chars_format::scientific).ptr;
  const std::string_view text(buffer, static_cast<std::size_t>(end - buffer));
  const std::size_t e = text.find('e');
  std::string digits;
  for (const char ch : text.substr(0, e)) {
    if (ch != '.') {
      digits += ch;
    }
  }
  int exponent = 0;
  std::from_chars(text.data() + e + (text[e + 1] == '+' ? 2 : 1), text.data() + text.size(), exponent);
  // digits[0] is worth 10^exponent: keep those down to 10^-precision.
  const int kept = exponent + 1 + precision;
  bool round_up = false;
  if (kept < 0) {
    digits.clear();
  } else if (static_cast<std::size_t>(kept) < digits.size()) {
    round_up = digits[static_cast<std::size_t>(kept)] >= '5';
    digits.resize(static_cast<std::size_t>(kept));
  } else {
    digits.append(static_cast<std::size_t>(kept) - digits.size(), '0');
  }
  if (round_up) {
    int i = static_cast<int>(digits.size()) - 1;
    for (; i >= 0 && digits[static_cast<std::size_t>(i)] == '9'; --i) {
      digits[static_cast<std::size_t>(i)] = '0';
    }
    if (i >= 0) {
      ++digits[static_cast<std::size_t>(i)];
    } else {
      digits.insert(digits.begin(), '1');
      ++exponent;
    }
  }
  // Now digits holds exponent + 1 + precision digits (none if that is < 1).
  const int whole = exponent + 1;
  std::string out;
  if (std::signbit(value)) {
    out += '-';
  }
  if (whole <= 0) {
    out += '0';
  } else {
    out.append(digits, 0, static_cast<std::size_t>(whole));
  }
  if (precision > 0) {
    out += '.';
    std::string fraction;
    if (whole < 0) {
      fraction.assign(static_cast<std::size_t>(std::min(-whole, precision)), '0');
    }
    fraction += digits.substr(static_cast<std::size_t>(std::max(whole, 0)));
    fraction.resize(static_cast<std::size_t>(precision), '0');
    out += fraction;
  }
  return out;
}

std::string fixed_right(double value, int width, int precision) {
  return right(fixed(value, precision), static_cast<std::size_t>(width));
}

std::string fixed_left(double value, int width, int precision) {
  return left(fixed(value, precision), static_cast<std::size_t>(width));
}

std::string left(std::string_view text, std::size_t width) {
  std::string out;
  util::pad_right(out, text, width);
  return out;
}

std::string right(std::string_view text, std::size_t width) {
  std::string out;
  util::pad_left(out, text, width);
  return out;
}

double precision(int correct, int count) {
  return correct == 0 || count == 0 ? 0.0 : 100.0 * correct / count;
}

double harmonic_mean(int correct, int gold, int system) {
  if (correct == 0 || gold == 0 || system == 0) {
    return 0.0;
  }
  const double p = 1.0 * correct / system;
  const double r = 1.0 * correct / gold;
  return 100 * 2 * p * r / (p + r);
}

void sort_scored(std::vector<Scored>& pairs) {
  std::stable_sort(pairs.begin(), pairs.end(), [](const Scored& one, const Scored& two) { return one.value > two.value; });
}

}  // namespace ccgi::evaluation::detail
