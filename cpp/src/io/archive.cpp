#include "ccgi/io/archive.hpp"

#include <zlib.h>

#include <array>
#include <cstring>
#include <exception>

namespace ccgi::io {

namespace {

// Lengths beyond this are taken for damage rather than allocated.
constexpr std::int64_t kLongestText = std::int64_t{1} << 28;

}  // namespace

struct ArchiveWriter::Impl {
  std::string path;
  gzFile gz = nullptr;
};

ArchiveWriter::ArchiveWriter(const std::filesystem::path& path) : impl_(std::make_unique<Impl>()) {
  impl_->path = path.string();
  impl_->gz = gzopen(impl_->path.c_str(), "wb");
  if (impl_->gz == nullptr) {
    throw ArchiveError("cannot create " + impl_->path);
  }
}

ArchiveWriter::~ArchiveWriter() {
  try {
    close();
  } catch (const std::exception&) {
    // A destructor must not throw; call close() to observe write errors.
  }
}

void ArchiveWriter::raw(const void* data, std::size_t bytes) {
  if (bytes == 0) {
    return;
  }
  if (impl_->gz == nullptr ||
      gzwrite(impl_->gz, data, static_cast<unsigned>(bytes)) != static_cast<int>(bytes)) {
    throw ArchiveError("cannot write " + impl_->path);
  }
}

void ArchiveWriter::boolean(bool value) {
  const unsigned char byte = value ? 1 : 0;
  raw(&byte, 1);
}

void ArchiveWriter::integer(std::int64_t value) {
  // Little endian, whatever the machine.
  std::array<unsigned char, 8> bytes{};
  auto bits = static_cast<std::uint64_t>(value);
  for (unsigned char& byte : bytes) {
    byte = static_cast<unsigned char>(bits & 0xFFu);
    bits >>= 8;
  }
  raw(bytes.data(), bytes.size());
}

void ArchiveWriter::real(double value) {
  std::uint64_t bits = 0;
  std::memcpy(&bits, &value, sizeof bits);
  integer(static_cast<std::int64_t>(bits));
}

void ArchiveWriter::text(std::string_view value) {
  size(value.size());
  raw(value.data(), value.size());
}

void ArchiveWriter::close() {
  if (impl_->gz == nullptr) {
    return;
  }
  const int result = gzclose(impl_->gz);
  impl_->gz = nullptr;
  if (result != Z_OK) {
    throw ArchiveError("cannot write " + impl_->path);
  }
}

struct ArchiveReader::Impl {
  std::string path;
  gzFile gz = nullptr;
};

ArchiveReader::ArchiveReader(const std::filesystem::path& path) : impl_(std::make_unique<Impl>()) {
  impl_->path = path.string();
  impl_->gz = gzopen(impl_->path.c_str(), "rb");
  if (impl_->gz == nullptr) {
    throw ArchiveError("cannot open " + impl_->path);
  }
}

ArchiveReader::~ArchiveReader() {
  if (impl_->gz != nullptr) {
    gzclose(impl_->gz);
  }
}

void ArchiveReader::raw(void* data, std::size_t bytes) {
  if (bytes == 0) {
    return;
  }
  if (gzread(impl_->gz, data, static_cast<unsigned>(bytes)) != static_cast<int>(bytes)) {
    throw ArchiveError(impl_->path + " ends early or is damaged");
  }
}

bool ArchiveReader::boolean() {
  unsigned char byte = 0;
  raw(&byte, 1);
  if (byte > 1) {
    throw ArchiveError(impl_->path + " is damaged");
  }
  return byte == 1;
}

std::int64_t ArchiveReader::integer() {
  std::array<unsigned char, 8> bytes{};
  raw(bytes.data(), bytes.size());
  std::uint64_t bits = 0;
  for (std::size_t i = bytes.size(); i-- > 0;) {
    bits = (bits << 8) | bytes[i];
  }
  return static_cast<std::int64_t>(bits);
}

std::size_t ArchiveReader::size() {
  const std::int64_t value = integer();
  if (value < 0) {
    throw ArchiveError(impl_->path + " is damaged");
  }
  return static_cast<std::size_t>(value);
}

double ArchiveReader::real() {
  const auto bits = static_cast<std::uint64_t>(integer());
  double value = 0;
  std::memcpy(&value, &bits, sizeof value);
  return value;
}

std::string ArchiveReader::text() {
  const std::int64_t length = integer();
  if (length < 0 || length > kLongestText) {
    throw ArchiveError(impl_->path + " is damaged");
  }
  std::string value(static_cast<std::size_t>(length), '\0');
  raw(value.data(), value.size());
  return value;
}

}  // namespace ccgi::io
