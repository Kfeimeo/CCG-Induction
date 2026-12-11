#include "ccgi/util/java_text.hpp"

#include <format>
#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <stdexcept>

namespace ccgi::util {

namespace {

bool is_java_space(char c) noexcept {
  return c == ' ' || c == '\t' || c == '\n' || c == '\x0B' || c == '\f' || c == '\r';
}

// Shortest round-trip digits of a positive finite double: "d[ddd]" and the
// decimal exponent of the first digit.
struct Digits {
  std::string digits;
  int exponent = 0;
};

Digits parse_scientific(const char* first, const char* last) {
  Digits result;
  const char* p = first;
  for (; p != last && *p != 'e'; ++p) {
    if (*p != '.') {
      result.digits.push_back(*p);
    }
  }
  ++p;  // 'e'
  std::from_chars(*p == '+' ? p + 1 : p, last, result.exponent);
  return result;
}

Digits shortest_digits(double positive) {
  std::array<char, 40> buffer{};
  auto end = std::to_chars(buffer.data(), buffer.data() + buffer.size(), positive, std::chars_format::scientific).ptr;
  Digits result = parse_scientific(buffer.data(), end);
  if (result.digits.size() == 1) {
    // Java always renders two digits and then prefers the closest two-digit
    // decimal that still identifies the value (4.9E-324 rather than 5.0E-324).
    end = std::to_chars(buffer.data(), buffer.data() + buffer.size(), positive, std::chars_format::scientific, 1).ptr;
    double reparsed = 0;
    std::from_chars(buffer.data(), end, reparsed);
    if (reparsed == positive) {
      result = parse_scientific(buffer.data(), end);
      if (result.digits.size() == 2 && result.digits[1] == '0') {
        result.digits.pop_back();
      }
    }
  }
  return result;
}

struct LowerRun {
  std::uint32_t first, last;
  std::int32_t delta;
  std::uint32_t step;
};

constexpr LowerRun kLowerRuns[] = {
#include "unicode_lower_table.inc"
};

std::uint32_t lower_code_point(std::uint32_t cp) noexcept {
  const auto* run = std::upper_bound(std::begin(kLowerRuns), std::end(kLowerRuns), cp,
                                     [](std::uint32_t value, const LowerRun& r) { return value < r.first; });
  if (run == std::begin(kLowerRuns)) {
    return cp;
  }
  --run;
  if (cp > run->last || (cp - run->first) % run->step != 0) {
    return cp;
  }
  return static_cast<std::uint32_t>(static_cast<std::int64_t>(cp) + run->delta);
}

void append_utf8(std::string& out, std::uint32_t cp) {
  if (cp < 0x80) {
    out.push_back(static_cast<char>(cp));
  } else if (cp < 0x800) {
    out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
    out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
  } else if (cp < 0x10000) {
    out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
    out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
    out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
  } else {
    out.push_back(static_cast<char>(0xF0 | (cp >> 18)));
    out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
    out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
    out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
  }
}

}  // namespace

std::string java_double_to_string(double value) {
  if (std::isnan(value)) {
    return "NaN";
  }
  std::string out;
  if (std::signbit(value)) {
    out.push_back('-');
    value = -value;
  }
  if (std::isinf(value)) {
    return out + "Infinity";
  }
  if (value == 0.0) {
    return out + "0.0";
  }
  const Digits d = shortest_digits(value);
  const int count = static_cast<int>(d.digits.size());
  if (value >= 1e-3 && value < 1e7) {
    if (d.exponent >= 0) {
      for (int i = 0; i <= d.exponent; ++i) {
        out.push_back(i < count ? d.digits[static_cast<std::size_t>(i)] : '0');
      }
      out.push_back('.');
      if (count > d.exponent + 1) {
        out.append(d.digits, static_cast<std::size_t>(d.exponent + 1));
      } else {
        out.push_back('0');
      }
    } else {
      out += "0.";
      out.append(static_cast<std::size_t>(-d.exponent - 1), '0');
      out += d.digits;
    }
  } else {
    out.push_back(d.digits[0]);
    out.push_back('.');
    if (count > 1) {
      out.append(d.digits, 1);
    } else {
      out.push_back('0');
    }
    out.push_back('E');
    out += std::to_string(d.exponent);
  }
  return out;
}

double java_parse_double(std::string_view text) {
  const std::string_view trimmed = java_trim(text);
  if (trimmed.empty()) {
    throw std::invalid_argument("empty number");
  }
  std::string_view body = trimmed;
  bool negative = false;
  if (body.front() == '+' || body.front() == '-') {
    negative = body.front() == '-';
    body.remove_prefix(1);
  }
  if (body == "Infinity") {
    return negative ? -std::numeric_limits<double>::infinity() : std::numeric_limits<double>::infinity();
  }
  if (body == "NaN") {
    return std::numeric_limits<double>::quiet_NaN();
  }
  // Java also accepts a trailing type suffix (1.5d, 2f).
  if (!body.empty() && (body.back() == 'd' || body.back() == 'D' || body.back() == 'f' || body.back() == 'F')) {
    body.remove_suffix(1);
  }
  if (body.empty() || !(std::isdigit(static_cast<unsigned char>(body.front())) || body.front() == '.')) {
    throw std::invalid_argument("not a number: " + std::string(text));
  }
  double value = 0;
  const auto result = std::from_chars(body.data(), body.data() + body.size(), value);
  if (result.ec == std::errc::result_out_of_range) {
    // from_chars leaves the value untouched; Java rounds to zero or infinity.
    value = std::strtod(std::string(body).c_str(), nullptr);
  } else if (result.ec != std::errc() || result.ptr != body.data() + body.size()) {
    throw std::invalid_argument("not a number: " + std::string(text));
  }
  return negative ? -value : value;
}

int java_parse_int(std::string_view text) {
  std::string_view body = text;
  if (!body.empty() && body.front() == '+') {
    body.remove_prefix(1);
    if (!body.empty() && body.front() == '-') {
      body = {};
    }
  }
  int value = 0;
  const auto result = std::from_chars(body.data(), body.data() + body.size(), value);
  if (body.empty() || result.ec != std::errc() || result.ptr != body.data() + body.size()) {
    throw std::invalid_argument("not an integer: \"" + std::string(text) + "\"");
  }
  return value;
}

bool java_parse_boolean(std::string_view text) noexcept {
  constexpr std::string_view kTrue = "true";
  return text.size() == kTrue.size() &&
         std::equal(text.begin(), text.end(), kTrue.begin(),
                    [](char a, char b) { return (a >= 'A' && a <= 'Z' ? a - 'A' + 'a' : a) == b; });
}

std::vector<std::string> java_split_whitespace(std::string_view text) {
  std::vector<std::string> fields;
  std::size_t i = 0;
  const std::size_t n = text.size();
  if (n == 0) {
    fields.emplace_back();
    return fields;
  }
  if (is_java_space(text[0])) {
    fields.emplace_back();  // the leading empty field Java keeps
    while (i < n && is_java_space(text[i])) {
      ++i;
    }
  }
  while (i < n) {
    const std::size_t start = i;
    while (i < n && !is_java_space(text[i])) {
      ++i;
    }
    fields.emplace_back(text.substr(start, i - start));
    while (i < n && is_java_space(text[i])) {
      ++i;
    }
  }
  if (fields.size() == 1 && fields[0].empty() && n > 0) {
    // Only whitespace: Java yields no fields at all after dropping trailing empties.
    fields.clear();
  }
  return fields;
}

std::vector<std::string> java_split(std::string_view text, std::string_view separator, int limit) {
  std::vector<std::string> fields;
  if (text.empty()) {
    fields.emplace_back();
    return fields;
  }
  std::size_t start = 0;
  while (limit <= 0 || static_cast<int>(fields.size()) < limit - 1) {
    const std::size_t at = text.find(separator, start);
    if (at == std::string_view::npos) {
      break;
    }
    fields.emplace_back(text.substr(start, at - start));
    start = at + separator.size();
  }
  fields.emplace_back(text.substr(start));
  if (limit == 0) {
    while (!fields.empty() && fields.back().empty()) {
      fields.pop_back();
    }
  }
  return fields;
}

std::string_view java_trim(std::string_view text) noexcept {
  while (!text.empty() && static_cast<unsigned char>(text.front()) <= 0x20) {
    text.remove_prefix(1);
  }
  while (!text.empty() && static_cast<unsigned char>(text.back()) <= 0x20) {
    text.remove_suffix(1);
  }
  return text;
}

std::string java_to_lower(std::string_view utf8) {
  std::string out;
  out.reserve(utf8.size());
  std::size_t i = 0;
  while (i < utf8.size()) {
    const auto lead = static_cast<unsigned char>(utf8[i]);
    if (lead < 0x80) {
      out.push_back(lead >= 'A' && lead <= 'Z' ? static_cast<char>(lead + 32) : static_cast<char>(lead));
      ++i;
      continue;
    }
    const std::size_t length = lead >= 0xF0 ? 4 : lead >= 0xE0 ? 3 : lead >= 0xC0 ? 2 : 1;
    if (length == 1 || i + length > utf8.size()) {
      out.push_back(static_cast<char>(lead));  // malformed byte: copy unchanged
      ++i;
      continue;
    }
    std::uint32_t cp = lead & (0xFFu >> (length + 1));
    for (std::size_t k = 1; k < length; ++k) {
      cp = (cp << 6) | (static_cast<unsigned char>(utf8[i + k]) & 0x3Fu);
    }
    if (cp == 0x130) {
      out += "i\xCC\x87";  // the single multi-character mapping: i + combining dot above
    } else {
      append_utf8(out, lower_code_point(cp));
    }
    i += length;
  }
  return out;
}

std::string java_array_to_string(const std::vector<std::string>& items) {
  std::string out = "[";
  for (std::size_t i = 0; i < items.size(); ++i) {
    if (i != 0) {
      out += ", ";
    }
    out += items[i];
  }
  out += "]";
  return out;
}

void append_json_string(std::string& out, std::string_view text) {
  static constexpr char kHex[] = "0123456789abcdef";
  out.push_back('"');
  for (std::size_t i = 0; i < text.size(); ++i) {
    const auto c = static_cast<unsigned char>(text[i]);
    switch (c) {
      case '"': out += "\\\""; break;
      case '\\': out += "\\\\"; break;
      case '\t': out += "\\t"; break;
      case '\b': out += "\\b"; break;
      case '\n': out += "\\n"; break;
      case '\r': out += "\\r"; break;
      case '\f': out += "\\f"; break;
      default:
        if (c < 0x20) {
          out += "\\u00";
          out.push_back(kHex[c >> 4]);
          out.push_back(kHex[c & 0xF]);
        } else if (c == 0xE2 && i + 2 < text.size() && static_cast<unsigned char>(text[i + 1]) == 0x80 &&
                   (static_cast<unsigned char>(text[i + 2]) == 0xA8 || static_cast<unsigned char>(text[i + 2]) == 0xA9)) {
          // U+2028 and U+2029 are always escaped by Gson.
          out += static_cast<unsigned char>(text[i + 2]) == 0xA8 ? "\\u2028" : "\\u2029";
          i += 2;
        } else {
          out.push_back(static_cast<char>(c));
        }
    }
  }
  out.push_back('"');
}

std::string java_fixed(double value, int precision) {
  if (std::isnan(value)) {
    return "NaN";
  }
  if (std::isinf(value)) {
    return value > 0 ? "Infinity" : "-Infinity";
  }
  return std::format("{:.{}f}", value, precision);
}

namespace {
std::size_t code_points(std::string_view text) {
  std::size_t length = 0;
  for (const char ch : text) {
    length += (static_cast<unsigned char>(ch) & 0xC0) != 0x80 ? 1 : 0;
  }
  return length;
}
}  // namespace

void pad_right(std::string& out, std::string_view text, std::size_t width) {
  out += text;
  const std::size_t length = code_points(text);
  if (length < width) {
    out.append(width - length, ' ');
  }
}

void pad_left(std::string& out, std::string_view text, std::size_t width) {
  const std::size_t length = code_points(text);
  if (length < width) {
    out.append(width - length, ' ');
  }
  out += text;
}

std::int32_t java_string_hash(std::string_view text) noexcept {
  std::uint32_t hash = 0;
  for (const char ch : text) {
    hash = 31u * hash + static_cast<unsigned char>(ch);
  }
  return static_cast<std::int32_t>(hash);
}

}  // namespace ccgi::util
