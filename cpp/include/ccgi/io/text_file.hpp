#pragma once

#include <filesystem>
#include <string>
#include <vector>

namespace ccgi::io {

/// Reads a text file into lines (without line terminators). Files whose name
/// ends in ".gz" are decompressed transparently, like the Java TextFile reader.
/// Throws std::runtime_error when the file cannot be opened or read.
std::vector<std::string> read_lines(const std::filesystem::path& path);

}  // namespace ccgi::io
