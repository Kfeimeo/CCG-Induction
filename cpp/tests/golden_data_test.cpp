// Checks that the Java reference data is present and readable from the C++
// test suite. Later phases compare the port's results against these files.
#include "ccgi/io/text_file.hpp"

#include <gtest/gtest.h>

#include <filesystem>
#include <string>

namespace {

const std::filesystem::path kGolden = CCGI_GOLDEN_DIR;

class GoldenData : public testing::TestWithParam<const char*> {};

TEST_P(GoldenData, HasLikelihoodTrajectory) {
  const auto lines = ccgi::io::read_lines(kGolden / GetParam() / "nll.jsonl.gz");
  ASSERT_FALSE(lines.empty());
  for (const std::string& line : lines) {
    EXPECT_TRUE(line.starts_with("{\"stage\":")) << line;
    EXPECT_NE(line.find("\"ll\":-"), std::string::npos) << line;
  }
}

TEST_P(GoldenData, HasCategoriesAndForests) {
  const auto dir = kGolden / GetParam();
  EXPECT_FALSE(ccgi::io::read_lines(dir / "categories.jsonl.gz").empty());
  int forests = 0;
  for (const auto& entry : std::filesystem::directory_iterator(dir)) {
    const std::string name = entry.path().filename().string();
    if (name.starts_with("forest.") || name.starts_with("io.")) {
      ++forests;
      const auto lines = ccgi::io::read_lines(entry.path());
      ASSERT_FALSE(lines.empty()) << name;
      EXPECT_TRUE(lines.front().starts_with("{\"id\":")) << name;
    }
  }
  EXPECT_GE(forests, 2);
}

INSTANTIATE_TEST_SUITE_P(Sets, GoldenData, testing::Values("sample", "tinystories60"));

}  // namespace
