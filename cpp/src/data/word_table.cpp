#include "ccgi/data/word_table.hpp"

#include <algorithm>

#include <mutex>

#include "ccgi/util/hash.hpp"

namespace ccgi::data {

std::int64_t WordTable::lex(std::string_view word) {
  const std::int64_t id = util::hash(word);
  {
    const std::shared_lock lock(mutex_);
    const auto it = words_.find(id);
    if (it != words_.end()) {
      if (it->second != word) {
        throw HashConflict("Hash Conflict: " + it->second + "\t" + std::string(word));
      }
      return id;
    }
  }
  const std::unique_lock lock(mutex_);
  const auto [it, inserted] = words_.try_emplace(id, word);
  if (!inserted && it->second != word) {
    throw HashConflict("Hash Conflict: " + it->second + "\t" + std::string(word));
  }
  return id;
}

std::string WordTable::word(std::int64_t id) const {
  const std::shared_lock lock(mutex_);
  return words_.at(id);
}

bool WordTable::contains(std::int64_t id) const {
  const std::shared_lock lock(mutex_);
  return words_.contains(id);
}

std::size_t WordTable::size() const {
  const std::shared_lock lock(mutex_);
  return words_.size();
}

std::vector<std::pair<std::int64_t, std::string>> WordTable::entries() const {
  const std::shared_lock lock(mutex_);
  std::vector<std::pair<std::int64_t, std::string>> all(words_.begin(), words_.end());
  std::sort(all.begin(), all.end());
  return all;
}

}  // namespace ccgi::data
