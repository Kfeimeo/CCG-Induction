#include "ccgi/util/logger.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <filesystem>
#include <string>
#include <vector>

namespace {

using ccgi::util::Logger;

TEST(Logger, WritesToFile) {
  const auto file = std::filesystem::temp_directory_path() / "ccgi_logger_test.log";
  {
    Logger logger(file);
    logger.set_echo(false);
    logger.log("a");
    logger.logln("b");
    logger.logln("Performing:", "  IO ");
    logger.log_only("only\n");
    logger.close();
    logger.log("after close is ignored");
  }
  EXPECT_EQ(ccgi::io::read_lines(file), (std::vector<std::string>{"ab", "Performing:            IO", "only"}));
  std::filesystem::remove(file);
}

TEST(Logger, Progress) {
  const auto file = std::filesystem::temp_directory_path() / "ccgi_logger_progress.log";
  Logger logger(file);
  logger.set_echo(false);
  for (int i = 0; i <= 1000; i += 100) {
    logger.stat(i);  // dots while the total is unknown
  }
  logger.set_total(3);
  logger.stat(0);
  logger.stat(2);
  logger.set_total(1);
  logger.percent(0);
  logger.close();
  EXPECT_EQ(ccgi::io::read_lines(file), (std::vector<std::string>{"..........\t\r0%\r100%\t\r100%\r100%\t"}));
  std::filesystem::remove(file);
}

TEST(Logger, TimeTable) {
  const auto file = std::filesystem::temp_directory_path() / "ccgi_logger_times.log";
  Logger logger(file);
  logger.set_echo(false);
  logger.timestamp("Performing IO");
  logger.timestamp("Test");
  logger.timestamp("Finish");
  logger.print_times();
  logger.close();
  const auto lines = ccgi::io::read_lines(file);
  const auto has = [&lines](const std::string& text) {
    return std::any_of(lines.begin(), lines.end(), [&](const std::string& l) { return l.find(text) != std::string::npos; });
  };
  EXPECT_TRUE(has("Distribution of Time"));
  EXPECT_TRUE(has("Startup"));
  EXPECT_TRUE(has("Performing IO"));
  std::filesystem::remove(file);
}

}  // namespace
