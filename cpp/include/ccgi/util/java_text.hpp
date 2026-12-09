#pragma once

// Text helpers that reproduce the behaviour of the Java standard library where
// the reference implementation depends on it.

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace ccgi::util {

/// Double.toString: shortest digits that round-trip, decimal notation for
/// 1e-3 <= |d| < 1e7 and "d.dddE±n" otherwise, always with a fractional digit.
std::string java_double_to_string(double value);

/// Double.parseDouble: surrounding whitespace is ignored, "Infinity" and "NaN"
/// are accepted. Throws std::invalid_argument on anything else.
double java_parse_double(std::string_view text);

/// Integer.parseInt: optional sign and decimal digits only, no whitespace.
/// Throws std::invalid_argument when malformed or out of the int range.
int java_parse_int(std::string_view text);

/// Boolean.parseBoolean: true only for "true" in any letter case.
bool java_parse_boolean(std::string_view text) noexcept;

/// String.split("\\s+"): splits on runs of ASCII whitespace. A leading empty
/// field is kept when the text starts with whitespace, trailing ones are dropped.
std::vector<std::string> java_split_whitespace(std::string_view text);

/// String.split(separator) / String.split(separator, limit) for a literal
/// separator. With limit 0 trailing empty fields are dropped; with a positive
/// limit at most that many fields are returned and the last holds the rest.
std::vector<std::string> java_split(std::string_view text, std::string_view separator, int limit = 0);

/// String.trim: removes leading and trailing characters <= U+0020.
std::string_view java_trim(std::string_view text) noexcept;

/// String.toLowerCase for UTF-8 text in a locale-neutral environment. Uses
/// Java's own code point mapping; the one context rule Java applies (capital
/// sigma at the end of a word) is not implemented.
std::string java_to_lower(std::string_view utf8);

/// Arrays.toString layout: "[a, b, c]".
std::string java_array_to_string(const std::vector<std::string>& items);

/// Writes a string as a JSON string literal the way Gson does with HTML
/// escaping disabled.
void append_json_string(std::string& out, std::string_view text);

/// String.format("%.Nf"): fixed notation, "Infinity", "-Infinity" and "NaN"
/// for the values without digits. (Java rounds exact ties up; this rounds
/// them to even.)
std::string java_fixed(double value, int precision);

/// String.hashCode of ASCII text.
[[nodiscard]] std::int32_t java_string_hash(std::string_view text) noexcept;

/// String.format("%-Ns") and ("%Ns"): pads to `width` characters (code
/// points) on the right or on the left.
void pad_right(std::string& out, std::string_view text, std::size_t width);
void pad_left(std::string& out, std::string_view text, std::size_t width);

}  // namespace ccgi::util
