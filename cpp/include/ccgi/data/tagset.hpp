#pragma once

#include <compare>
#include <filesystem>
#include <optional>
#include <shared_mutex>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace ccgi::data {

class Tagset;

/// A part-of-speech tag: an index into the tag strings of its Tagset.
class Pos {
 public:
  Pos() = default;
  [[nodiscard]] int id() const noexcept { return id_; }
  friend auto operator<=>(Pos, Pos) = default;

 private:
  friend class Tagset;
  explicit Pos(int id) : id_(id) {}
  int id_ = 0;  // 0 is Tagset::none()
};

/// The tag inventory and its classes: verbs, nouns, conjunctions, punctuation
/// and so on (CCGInduction.data.Tagset). The reference keeps it in static
/// fields; here one instance belongs to an experiment. Thread-safe.
class Tagset {
 public:
  /// Starts with the built-in punctuation marks.
  Tagset();

  /// The tag with this name, created on first use.
  Pos intern(std::string_view name);
  /// The tag with this name if it has been seen before.
  [[nodiscard]] std::optional<Pos> find(std::string_view name) const;
  /// The tag standing for "no tag" (a missing value in JSON input).
  Pos null_tag();
  [[nodiscard]] bool is_null(Pos tag) const;
  /// The tag's name; "null" for null_tag().
  [[nodiscard]] std::string name(Pos tag) const;
  [[nodiscard]] static Pos none() noexcept { return Pos(0); }

  /// True for the number tags "NUM" and "CD".
  [[nodiscard]] bool is_number(Pos tag) const;

  /// Reads a tag mapping file: one tag per line followed by its classes
  /// (verb, top, noun, QP, M, conj, punct, prep), or "LEFT RIGHT bracket".
  /// "//" starts a comment.
  void read_tag_mapping(const std::filesystem::path& file);
  void read_tag_mapping(std::span<const std::string> lines);

  /// Text form of all classes, one per line; deserialize() merges it back in.
  [[nodiscard]] std::string serialize() const;
  void deserialize(std::string_view text);

  [[nodiscard]] std::vector<Pos> tags() const;
  [[nodiscard]] std::vector<Pos> verbs() const;
  [[nodiscard]] std::vector<Pos> verbs_top() const;
  [[nodiscard]] std::vector<Pos> nouns() const;
  [[nodiscard]] std::vector<Pos> quantifier_phrases() const;
  [[nodiscard]] std::vector<Pos> measures() const;
  [[nodiscard]] std::vector<Pos> conjunctions() const;
  [[nodiscard]] std::vector<Pos> punctuation() const;
  [[nodiscard]] std::vector<Pos> prepositions() const;

  [[nodiscard]] bool is_verb(Pos tag) const;
  [[nodiscard]] bool is_verb_top(Pos tag) const;
  [[nodiscard]] bool is_noun(Pos tag) const;
  [[nodiscard]] bool is_conjunction(Pos tag) const;
  [[nodiscard]] bool is_punctuation(Pos tag) const;

  /// Adds a tag to the inventory (no class).
  void add_tag(Pos tag);
  /// Adds a tag to the inventory and to the punctuation class.
  void add_punctuation_tag(Pos tag);
  /// Removes a tag from the inventory and from every class but QP and M.
  void remove(Pos tag);

  /// Normalises a number token: years become X-YEAR-X, fractions X-FRAC-X,
  /// times X-TIME-X and every other digit an X.
  [[nodiscard]] static std::string convert_number(std::string_view word);

 private:
  using Set = std::vector<Pos>;
  Pos intern_locked(std::string_view name);
  static void add(Set& set, Pos tag);
  static bool contains(const Set& set, Pos tag);
  [[nodiscard]] std::string simple_array(const Set& set) const;

  mutable std::shared_mutex mutex_;
  std::vector<std::string> strings_;
  int null_id_ = -1;
  Set verbs_, verbs_top_, nouns_, qps_, ms_, conj_, punct_, tags_, prep_;
};

}  // namespace ccgi::data
