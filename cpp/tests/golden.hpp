#pragma once

// Access to the Java reference data (golden/README.md) from tests.

#include <filesystem>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "ccgi/io/text_file.hpp"

namespace ccgi::test {

inline std::filesystem::path repo_root() { return CCGI_REPO_ROOT; }
inline std::filesystem::path golden_dir() { return repo_root() / "golden" / "reference"; }

/// Parses a golden .jsonl(.gz) file, one JSON value per line.
inline std::vector<nlohmann::json> read_jsonl(const std::filesystem::path& file) {
  std::vector<nlohmann::json> records;
  for (const std::string& line : io::read_lines(file)) {
    if (!line.empty()) {
      records.push_back(nlohmann::json::parse(line));
    }
  }
  return records;
}

}  // namespace ccgi::test
