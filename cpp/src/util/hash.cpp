#include "ccgi/util/hash.hpp"

#include <array>

namespace ccgi::util {

namespace {

constexpr std::array<std::uint64_t, 256> make_table() {
  std::array<std::uint64_t, 256> table{};
  std::uint64_t h = 0x544B2FBACAAF1684ULL;
  for (auto& entry : table) {
    for (int j = 0; j < 31; ++j) {
      h = (h >> 7) ^ h;
      h = (h << 11) ^ h;
      h = (h >> 10) ^ h;
    }
    entry = h;
  }
  return table;
}

constexpr std::array<std::uint64_t, 256> kTable = make_table();

}  // namespace

std::int64_t hash(std::string_view utf8) noexcept {
  std::uint64_t h = 0xBB40E64DA205B064ULL;
  for (const char c : utf8) {
    h = (h * 7664345821815920749ULL) ^ kTable[static_cast<unsigned char>(c)];
  }
  return static_cast<std::int64_t>(h);
}

}  // namespace ccgi::util
