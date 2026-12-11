#include "ccgi/version.hpp"

#include <gtest/gtest.h>

#include <algorithm>

TEST(Version, IsSemantic) {
  const std::string_view v = ccgi::version();
  EXPECT_EQ(std::count(v.begin(), v.end(), '.'), 2) << v;
}
