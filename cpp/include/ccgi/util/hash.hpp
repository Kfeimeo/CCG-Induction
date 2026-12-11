#pragma once

#include <cstdint>
#include <string_view>

namespace ccgi::util {

/// 64-bit string hash of the reference implementation (CCGInduction.utils.Hash).
/// Word and category ids are these hashes, so ids agree with the Java code.
std::int64_t hash(std::string_view utf8) noexcept;

}  // namespace ccgi::util
