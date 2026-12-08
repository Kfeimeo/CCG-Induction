#include "ccgi/math/log.hpp"
#include "ccgi/util/hash.hpp"
#include "ccgi/util/java_text.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <map>

#include "golden.hpp"

namespace {

using namespace ccgi;

// Java's Math.exp/log and the C library may differ in the last bit.
constexpr double kTolerance = 1e-12;

void expect_close(double actual, double expected, const std::string& what) {
  if (std::isnan(expected) || std::isinf(expected) || expected == 0.0) {
    EXPECT_EQ(util::java_double_to_string(actual), util::java_double_to_string(expected)) << what;
    return;
  }
  // Results next to zero come from cancellation (log(1) computed as a sum),
  // so they are compared absolutely.
  EXPECT_LE(std::fabs(actual - expected), kTolerance * std::max(1.0, std::fabs(expected))) << what;
}

TEST(LogMath, MatchesJavaOnTheGoldenGrid) {
  const auto records = test::read_jsonl(test::golden_dir() / "static" / "math.jsonl.gz");
  ASSERT_GT(records.size(), 5000u);
  std::map<std::string, int> seen;
  for (const auto& record : records) {
    const std::string fn = record.at("fn");
    const std::string expected = record.at("out");
    std::vector<double> args;
    for (const auto& arg : record.at("args")) {
      args.push_back(util::java_parse_double(arg.get<std::string>()));
    }
    const std::string what = record.dump();
    ++seen[fn];

    if (fn == "equal") {
      // The second operand of the random cases is not recorded; only the grid is checked.
      if (args[0] != args[1] || expected == "true") {
        EXPECT_EQ(math::log::equal(args[0], args[1]) ? "true" : "false", expected) << what;
      }
      continue;
    }
    if (fn == "one") {
      EXPECT_EQ(math::log::is_one(args[0]) ? "true" : "false", expected) << what;
      continue;
    }
    const auto call = [&]() -> double {
      if (fn == "add") return math::log::add(args[0], args[1]);
      if (fn == "div") return math::log::div(args[0], args[1]);
      if (fn == "mul") return math::log::mul(args[0], args[1]);
      if (fn == "subtract") return math::log::subtract(args[0], args[1]);
      if (fn == "digamma") return math::digamma(args[0]);
      if (fn == "sum") return math::log::sum(args);
      if (fn == "prod") return math::log::sorted_product(args);
      if (fn == "logDouble") {
        math::LogAccumulator accumulator;
        for (const double arg : args) {
          accumulator.add(arg);
        }
        return accumulator.value();
      }
      ADD_FAILURE() << "unknown function " << fn;
      return 0;
    };
    if (expected == "MathException") {
      EXPECT_THROW(call(), math::MathError) << what;
    } else {
      double actual = 0;
      ASSERT_NO_THROW(actual = call()) << what;
      expect_close(actual, util::java_parse_double(expected), what);
    }
  }
  for (const char* fn : {"add", "div", "mul", "subtract", "equal", "one", "digamma", "sum", "prod", "logDouble"}) {
    EXPECT_GT(seen[fn], 0) << fn;
  }
}

TEST(LogMath, MulOverloads) {
  EXPECT_EQ(math::log::mul(-1.0, -2.0, -3.0), -6.0);
  EXPECT_EQ(math::log::mul(-1.0, -2.0, -3.0, -4.0), -10.0);
  EXPECT_EQ(math::log::mul(-1.0, math::log::kZero, std::nan("")), math::log::kZero);
}

TEST(LogMath, TrySubtract) {
  EXPECT_THROW(math::log::try_subtract(-2.0, -1.0), math::MathError);
  EXPECT_EQ(math::log::try_subtract(-1.0, math::log::kZero), -1.0);
  EXPECT_NEAR(math::log::try_subtract(std::log(0.75), std::log(0.25)), std::log(0.5), 1e-15);
}

TEST(LogMath, Accumulator) {
  math::LogAccumulator a(std::log(0.25));
  math::LogAccumulator b;
  b.add(std::log(0.5));
  a.merge(b);
  EXPECT_NEAR(a.value(), std::log(0.75), 1e-15);
  a.clear();
  EXPECT_EQ(a.value(), math::log::kZero);
  a.set(-3.0);
  EXPECT_EQ(a.value(), -3.0);
}

TEST(Hash, MatchesJava) {
  const auto records = test::read_jsonl(test::golden_dir() / "static" / "hash.jsonl.gz");
  ASSERT_GT(records.size(), 400u);
  for (const auto& record : records) {
    EXPECT_EQ(std::to_string(util::hash(record.at("s").get<std::string>())), record.at("h").get<std::string>())
        << record.at("s");
  }
}

}  // namespace
