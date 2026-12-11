#pragma once

// A gzip stream of integers, reals and strings: the format of saved models.
// Not the Java serialisation of the original; files of the two versions
// cannot be exchanged.

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>

namespace ccgi::io {

class ArchiveError : public std::runtime_error {
 public:
  using std::runtime_error::runtime_error;
};

class ArchiveWriter {
 public:
  explicit ArchiveWriter(const std::filesystem::path& path);
  ~ArchiveWriter();
  ArchiveWriter(const ArchiveWriter&) = delete;
  ArchiveWriter& operator=(const ArchiveWriter&) = delete;

  void boolean(bool value);
  void integer(std::int64_t value);
  void size(std::size_t value) { integer(static_cast<std::int64_t>(value)); }
  /// The bits of the value: what is read is what was written.
  void real(double value);
  void text(std::string_view value);
  /// Flushes and closes; throws ArchiveError when the data could not be written.
  void close();

 private:
  void raw(const void* data, std::size_t bytes);
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

/// Throws ArchiveError when the file ends early or holds something else.
class ArchiveReader {
 public:
  explicit ArchiveReader(const std::filesystem::path& path);
  ~ArchiveReader();
  ArchiveReader(const ArchiveReader&) = delete;
  ArchiveReader& operator=(const ArchiveReader&) = delete;

  [[nodiscard]] bool boolean();
  [[nodiscard]] std::int64_t integer();
  [[nodiscard]] std::size_t size();
  [[nodiscard]] double real();
  [[nodiscard]] std::string text();

 private:
  void raw(void* data, std::size_t bytes);
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace ccgi::io
