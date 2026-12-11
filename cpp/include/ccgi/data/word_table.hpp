#pragma once

#include <cstdint>
#include <shared_mutex>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace ccgi::data {

/// Thrown when two different strings hash to the same id.
class HashConflict : public std::logic_error {
 public:
  using std::logic_error::logic_error;
};

/// Maps lexical strings (words, tags) to ids and back. An id is the 64-bit
/// hash of the string, exactly as in the reference (Grammar.Lex / Grammar.Words).
/// Thread-safe.
class WordTable {
 public:
  /// The id of `word`, registering it on first use.
  std::int64_t lex(std::string_view word);
  /// The string behind an id; throws std::out_of_range for an unknown id.
  [[nodiscard]] std::string word(std::int64_t id) const;
  [[nodiscard]] bool contains(std::int64_t id) const;
  [[nodiscard]] std::size_t size() const;
  /// Every word with its id, in order of the ids.
  [[nodiscard]] std::vector<std::pair<std::int64_t, std::string>> entries() const;

 private:
  mutable std::shared_mutex mutex_;
  std::unordered_map<std::int64_t, std::string> words_;
};

}  // namespace ccgi::data
