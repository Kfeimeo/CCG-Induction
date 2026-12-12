#include "ccgi/io/text_file.hpp"

#include <zlib.h>

#include <array>
#include <cstdio>
#include <stdexcept>

namespace ccgi::io {

struct LineReader::Impl {
  gzFile file = nullptr;
  std::string path;
  std::array<char, 1 << 16> buffer{};
  int size = 0;
  int position = 0;
  bool finished = false;

  // Refills the buffer; returns false at the end of the file.
  bool fill() {
    if (finished) {
      return false;
    }
    size = gzread(file, buffer.data(), static_cast<unsigned>(buffer.size()));
    position = 0;
    if (size < 0) {
      throw std::runtime_error("cannot read " + path);
    }
    if (size == 0) {
      finished = true;
      return false;
    }
    return true;
  }
};

LineReader::LineReader(const std::filesystem::path& path) : impl_(std::make_unique<Impl>()) {
  // gzopen reads plain files unchanged, so one code path serves both kinds.
  impl_->path = path.string();
  impl_->file = gzopen(impl_->path.c_str(), "rb");
  if (impl_->file == nullptr) {
    throw std::runtime_error("cannot open " + impl_->path);
  }
}

LineReader::~LineReader() {
  if (impl_->file != nullptr) {
    gzclose(impl_->file);
  }
}

bool LineReader::next(std::string& line) {
  line.clear();
  bool any = false;
  while (true) {
    if (impl_->position == impl_->size && !impl_->fill()) {
      break;
    }
    any = true;
    const char c = impl_->buffer[static_cast<std::size_t>(impl_->position++)];
    if (c == '\n') {
      if (!line.empty() && line.back() == '\r') {
        line.pop_back();
      }
      return true;
    }
    line.push_back(c);
  }
  return any;
}

std::vector<std::string> read_lines(const std::filesystem::path& path) {
  LineReader reader(path);
  std::vector<std::string> lines;
  std::string line;
  while (reader.next(line)) {
    lines.push_back(line);
  }
  return lines;
}

struct TextWriter::Impl {
  std::string path;
  gzFile gz = nullptr;
  std::FILE* plain = nullptr;
};

TextWriter::TextWriter(const std::filesystem::path& path) : impl_(std::make_unique<Impl>()) {
  impl_->path = path.string();
  if (impl_->path.ends_with(".gz")) {
    impl_->gz = gzopen(impl_->path.c_str(), "wb");
  } else {
#ifdef _MSC_VER
    // The variant MSVC asks for; it is not part of the other standard libraries.
    if (fopen_s(&impl_->plain, impl_->path.c_str(), "wb") != 0) {
      impl_->plain = nullptr;
    }
#else
    impl_->plain = std::fopen(impl_->path.c_str(), "wb");
#endif
  }
  if (impl_->gz == nullptr && impl_->plain == nullptr) {
    throw std::runtime_error("cannot create " + impl_->path);
  }
}

TextWriter::~TextWriter() {
  try {
    close();
  } catch (const std::exception&) {
    // A destructor must not throw; call close() to observe write errors.
  }
}

void TextWriter::write(std::string_view text) {
  if (text.empty()) {
    return;
  }
  bool ok = false;
  if (impl_->gz != nullptr) {
    ok = gzwrite(impl_->gz, text.data(), static_cast<unsigned>(text.size())) == static_cast<int>(text.size());
  } else if (impl_->plain != nullptr) {
    ok = std::fwrite(text.data(), 1, text.size(), impl_->plain) == text.size();
  }
  if (!ok) {
    throw std::runtime_error("cannot write " + impl_->path);
  }
}

void TextWriter::close() {
  bool ok = true;
  if (impl_->gz != nullptr) {
    ok = gzclose(impl_->gz) == Z_OK;
    impl_->gz = nullptr;
  }
  if (impl_->plain != nullptr) {
    ok = std::fclose(impl_->plain) == 0;
    impl_->plain = nullptr;
  }
  if (!ok) {
    throw std::runtime_error("cannot write " + impl_->path);
  }
}

}  // namespace ccgi::io
