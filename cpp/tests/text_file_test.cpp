#include "ccgi/io/text_file.hpp"

#include <gtest/gtest.h>
#include <zlib.h>

#include <filesystem>
#include <fstream>
#include <stdexcept>

namespace {

std::filesystem::path temp_file(const std::string& name) {
  return std::filesystem::temp_directory_path() / ("ccgi_text_file_test_" + name);
}

TEST(TextFile, ReadsPlainLines) {
  const auto path = temp_file("plain.txt");
  std::ofstream(path, std::ios::binary) << "one\ntwo\r\n\nlast";
  const auto lines = ccgi::io::read_lines(path);
  EXPECT_EQ(lines, (std::vector<std::string>{"one", "two", "", "last"}));
  std::filesystem::remove(path);
}

TEST(TextFile, ReadsGzipLines) {
  const auto path = temp_file("packed.txt.gz");
  gzFile out = gzopen(path.string().c_str(), "wb");
  ASSERT_NE(out, nullptr);
  gzputs(out, "alpha\nbeta\n");
  gzclose(out);
  EXPECT_EQ(ccgi::io::read_lines(path), (std::vector<std::string>{"alpha", "beta"}));
  std::filesystem::remove(path);
}

TEST(TextFile, EmptyFileHasNoLines) {
  const auto path = temp_file("empty.txt");
  std::ofstream(path, std::ios::binary).flush();
  EXPECT_TRUE(ccgi::io::read_lines(path).empty());
  std::filesystem::remove(path);
}

TEST(TextFile, MissingFileThrows) {
  EXPECT_THROW(ccgi::io::read_lines(temp_file("does_not_exist")), std::runtime_error);
}

}  // namespace
