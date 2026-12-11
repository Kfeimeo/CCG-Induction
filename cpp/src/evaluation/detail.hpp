#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#include "ccgi/ccg/atoms.hpp"
#include "ccgi/util/java_text.hpp"

namespace ccgi::evaluation::detail {

/// String.format("%.Nf") with Java's rounding: the shortest digits that
/// name the value, rounded half up.
[[nodiscard]] std::string fixed(double value, int precision);
/// "%W.Nf" and "%-W.Nf".
[[nodiscard]] std::string fixed_right(double value, int width, int precision);
[[nodiscard]] std::string fixed_left(double value, int width, int precision);
/// "%-Ws" and "%Ws".
[[nodiscard]] std::string left(std::string_view text, std::size_t width);
[[nodiscard]] std::string right(std::string_view text, std::size_t width);

/// SimpleMath.Precision and HarmonicMean, in percent; 0 where a count is 0.
[[nodiscard]] double precision(int correct, int count);
[[nodiscard]] double harmonic_mean(int correct, int gold, int system);

/// A HashMap<String, V> of Java as far as its order goes: the reports sort
/// by count with a stable sort, so entries with equal counts stay in the
/// order of the hash table.
template <class V>
class JavaMap {
 public:
  V& operator[](const std::string& key) {
    const auto [slot, fresh] = index_.try_emplace(key, items_.size());
    if (fresh) {
      items_.emplace_back(key, V{});
    }
    return items_[slot->second].second;
  }
  [[nodiscard]] const V* find(const std::string& key) const {
    const auto slot = index_.find(key);
    return slot == index_.end() ? nullptr : &items_[slot->second].second;
  }
  [[nodiscard]] V get(const std::string& key) const {
    const V* value = find(key);
    return value == nullptr ? V{} : *value;
  }
  [[nodiscard]] bool empty() const noexcept { return items_.empty(); }
  void clear() {
    index_.clear();
    items_.clear();
  }
  /// The keys as Java iterates them: by bucket, then as they were put.
  [[nodiscard]] std::vector<std::string> keys() const {
    std::size_t buckets = 16;
    while (items_.size() * 4 > buckets * 3) {
      buckets *= 2;
    }
    std::vector<std::pair<std::size_t, std::size_t>> order;
    for (std::size_t i = 0; i < items_.size(); ++i) {
      const auto hash = static_cast<std::uint32_t>(util::java_string_hash(items_[i].first));
      order.emplace_back((hash ^ (hash >> 16)) & (buckets - 1), i);
    }
    std::sort(order.begin(), order.end());
    std::vector<std::string> keys;
    for (const auto& [bucket, i] : order) {
      keys.push_back(items_[i].first);
    }
    return keys;
  }

 private:
  std::unordered_map<std::string, std::size_t> index_;
  std::vector<std::pair<std::string, V>> items_;
};

/// The number of an argument after a simplification of the category that
/// may have removed the first one (CCGCategoryUtilities.simplifyCCG and
/// dropArgNoFeats with an argument).
[[nodiscard]] int simplify_ccg_argument(const std::string& category, int argument, ccg::Atoms& atoms);
[[nodiscard]] int drop_arg_no_feats_argument(const std::string& category, int argument, ccg::Atoms& atoms);

/// A key with its value; sorted by value, largest first (ObjectDoublePair).
struct Scored {
  std::string content;
  double value = 0;
};
void sort_scored(std::vector<Scored>& pairs);

}  // namespace ccgi::evaluation::detail
