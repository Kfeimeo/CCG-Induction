#include "ccgi/io/text_file.hpp"

#include <zlib.h>

#include <array>
#include <stdexcept>

namespace ccgi::io {

std::vector<std::string> read_lines(const std::filesystem::path& path) {
  // gzopen reads plain files unchanged, so one code path serves both kinds.
  gzFile file = gzopen(path.string().c_str(), "rb");
  if (file == nullptr) {
    throw std::runtime_error("cannot open " + path.string());
  }

  std::vector<std::string> lines;
  std::string current;
  bool pending = false;  // true while `current` holds an unterminated line
  std::array<char, 1 << 16> buffer{};
  int count = 0;
  while ((count = gzread(file, buffer.data(), static_cast<unsigned>(buffer.size()))) > 0) {
    for (int i = 0; i < count; ++i) {
      const char c = buffer[static_cast<std::size_t>(i)];
      if (c == '\n') {
        if (!current.empty() && current.back() == '\r') {
          current.pop_back();
        }
        lines.push_back(std::move(current));
        current.clear();
        pending = false;
      } else {
        current.push_back(c);
        pending = true;
      }
    }
  }
  const bool failed = count < 0;
  gzclose(file);
  if (failed) {
    throw std::runtime_error("cannot read " + path.string());
  }
  if (pending) {
    lines.push_back(std::move(current));
  }
  return lines;
}

}  // namespace ccgi::io
