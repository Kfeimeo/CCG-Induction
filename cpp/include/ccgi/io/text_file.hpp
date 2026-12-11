#pragma once

#include <filesystem>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace ccgi::io {

/// Reads a text file into lines (without line terminators). Files whose name
/// ends in ".gz" are decompressed transparently, like the Java TextFile reader.
/// Throws std::runtime_error when the file cannot be opened or read.
std::vector<std::string> read_lines(const std::filesystem::path& path);

/// Sequential line reader with the same transparent decompression.
class LineReader {
 public:
  explicit LineReader(const std::filesystem::path& path);
  ~LineReader();
  LineReader(const LineReader&) = delete;
  LineReader& operator=(const LineReader&) = delete;

  /// Reads the next line into `line`; returns false at the end of the file.
  bool next(std::string& line);

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

/// Text writer; a name ending in ".gz" produces a gzip file.
class TextWriter {
 public:
  explicit TextWriter(const std::filesystem::path& path);
  ~TextWriter();
  TextWriter(const TextWriter&) = delete;
  TextWriter& operator=(const TextWriter&) = delete;

  void write(std::string_view text);
  /// Flushes and closes; throws std::runtime_error when the data could not be written.
  void close();

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace ccgi::io
