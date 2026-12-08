#include "ccgi/util/java_text.hpp"

#include <gtest/gtest.h>

#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>

#include "golden.hpp"

namespace {

using namespace ccgi::util;
using Strings = std::vector<std::string>;

TEST(JavaText, DoubleToStringMatchesJava) {
  const auto records = ccgi::test::read_jsonl(ccgi::test::golden_dir() / "static" / "doubles.jsonl.gz");
  ASSERT_GT(records.size(), 3000u);
  for (const auto& record : records) {
    const auto bits = std::stoull(record.at("bits").get<std::string>(), nullptr, 16);
    const double value = std::bit_cast<double>(static_cast<std::uint64_t>(bits));
    const std::string expected = record.at("s").get<std::string>();
    EXPECT_EQ(java_double_to_string(value), expected) << record.at("bits");
    if (!std::isnan(value)) {
      EXPECT_EQ(std::bit_cast<std::uint64_t>(java_parse_double(expected)), bits) << expected;
    }
  }
}

TEST(JavaText, ParseDouble) {
  EXPECT_EQ(java_parse_double(" 0.001 "), 0.001);
  EXPECT_EQ(java_parse_double("-25"), -25.0);
  EXPECT_EQ(java_parse_double("1.0E-4"), 1e-4);
  EXPECT_EQ(java_parse_double("2500.0"), 2500.0);
  EXPECT_EQ(java_parse_double("-Infinity"), -std::numeric_limits<double>::infinity());
  EXPECT_TRUE(std::isnan(java_parse_double("NaN")));
  EXPECT_THROW(java_parse_double(""), std::invalid_argument);
  EXPECT_THROW(java_parse_double("abc"), std::invalid_argument);
  EXPECT_THROW(java_parse_double("1.5x"), std::invalid_argument);
}

TEST(JavaText, ParseInt) {
  EXPECT_EQ(java_parse_int("42"), 42);
  EXPECT_EQ(java_parse_int("-7"), -7);
  EXPECT_EQ(java_parse_int("+7"), 7);
  EXPECT_THROW(java_parse_int(" 7"), std::invalid_argument);
  EXPECT_THROW(java_parse_int("7.0"), std::invalid_argument);
  EXPECT_THROW(java_parse_int(""), std::invalid_argument);
  EXPECT_THROW(java_parse_int("99999999999"), std::invalid_argument);
}

TEST(JavaText, ParseBoolean) {
  EXPECT_TRUE(java_parse_boolean("true"));
  EXPECT_TRUE(java_parse_boolean("TRUE"));
  EXPECT_FALSE(java_parse_boolean("yes"));
  EXPECT_FALSE(java_parse_boolean(" true"));
}

TEST(JavaText, SplitWhitespace) {
  EXPECT_EQ(java_split_whitespace("1\tThe  _ DT"), (Strings{"1", "The", "_", "DT"}));
  EXPECT_EQ(java_split_whitespace("  a b  "), (Strings{"", "a", "b"}));
  EXPECT_EQ(java_split_whitespace(""), (Strings{""}));
  EXPECT_EQ(java_split_whitespace("   "), Strings{});
}

TEST(JavaText, SplitLiteral) {
  EXPECT_EQ(java_split("a=b=c", "=", 2), (Strings{"a", "b=c"}));
  EXPECT_EQ(java_split("a=", "=", 2), (Strings{"a", ""}));
  EXPECT_EQ(java_split("a", "=", 2), (Strings{"a"}));
  EXPECT_EQ(java_split("x # y # z", "#"), (Strings{"x ", " y ", " z"}));
  EXPECT_EQ(java_split("a,b,,", ","), (Strings{"a", "b"}));
  EXPECT_EQ(java_split("#", "#"), Strings{});
  EXPECT_EQ(java_split("", ","), (Strings{""}));
  EXPECT_EQ(java_split("// note", "//"), (Strings{"", " note"}));
}

TEST(JavaText, Trim) {
  EXPECT_EQ(java_trim(" \t x y\r\n"), "x y");
  EXPECT_EQ(java_trim("   "), "");
}

TEST(JavaText, ToLower) {
  EXPECT_EQ(java_to_lower("Hello, WORLD_42"), "hello, world_42");
  EXPECT_EQ(java_to_lower("\u00C9COLE \u0416\u0423\u041A"), "\u00E9cole \u0436\u0443\u043A");
  EXPECT_EQ(java_to_lower("\u0130"), "i\u0307");
  EXPECT_EQ(java_to_lower("\u4E2D\u6587 \U0001F600"), "\u4E2D\u6587 \U0001F600");
  EXPECT_EQ(java_to_lower("\U00010400"), "\U00010428");  // Deseret, outside the BMP
}

TEST(JavaText, JsonString) {
  std::string out;
  append_json_string(out, "a\"b\\c\td\n\x01 <&> \u00E9 \u2028");
  EXPECT_EQ(out, "\"a\\\"b\\\\c\\td\\n\\u0001 <&> \u00E9 \\u2028\"");
}

TEST(JavaText, ArrayToString) {
  EXPECT_EQ(java_array_to_string({}), "[]");
  EXPECT_EQ(java_array_to_string({"a", "b"}), "[a, b]");
}

}  // namespace
