#pragma once

#include <array>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "ccgi/config/configuration.hpp"
#include "ccgi/data/tagset.hpp"
#include "ccgi/data/word_table.hpp"

namespace ccgi::data {

/// One token of a sentence: its word forms, its tags in every tag scheme and,
/// when given, the lexical categories it is restricted to
/// (CCGInduction.data.LexicalToken).
class LexicalToken {
 public:
  LexicalToken(std::int64_t raw, std::int64_t word, std::int64_t lemma, Pos coarse, Pos fine, Pos universal,
               Pos induced, std::string_view fbid)
      : word_(word), lemma_(lemma), raw_(raw), tags_{coarse, fine, universal, induced} {
    if (fbid != "_") {
      freebase_ = fbid;
    }
  }

  /// The tag in the scheme the experiment parses with.
  [[nodiscard]] Pos tag(config::TagType type) const noexcept { return tags_[slot(type)]; }
  void set_tag(config::TagType type, Pos tag) noexcept { tags_[slot(type)] = tag; }

  [[nodiscard]] Pos coarse() const noexcept { return tags_[0]; }
  [[nodiscard]] Pos fine() const noexcept { return tags_[1]; }
  [[nodiscard]] Pos universal() const noexcept { return tags_[2]; }
  [[nodiscard]] Pos induced() const noexcept { return tags_[3]; }
  void set_induced(Pos tag) noexcept { tags_[3] = tag; }

  /// Normalised word form (lower-cased, numbers collapsed).
  [[nodiscard]] std::int64_t word() const noexcept { return word_; }
  void set_word(std::int64_t id) noexcept { word_ = id; }
  /// The word exactly as it appeared in the corpus.
  [[nodiscard]] std::int64_t raw_word() const noexcept { return raw_; }
  [[nodiscard]] std::int64_t lemma() const noexcept { return lemma_; }

  /// The word if it is among the learned words, otherwise "UNK:<tag>".
  template <typename LearnedWords>
  [[nodiscard]] std::int64_t word_or_tag(const LearnedWords& learned, WordTable& words, const Tagset& tagset,
                                         config::TagType type) const {
    return learned.contains(word_) ? word_ : words.lex("UNK:" + tagset.name(tag(type)));
  }

  /// Categories this token may take; absent when unrestricted.
  [[nodiscard]] const std::optional<std::vector<std::int64_t>>& categories() const noexcept { return categories_; }
  void set_categories(std::vector<std::int64_t> categories) { categories_ = std::move(categories); }

  /// Freebase id of the entity this token belongs to, or "".
  [[nodiscard]] const std::string& fbid() const noexcept { return freebase_; }

  /// "%-25s %-20s %-10s %-10s %-10s %-10s\n": word, lemma and the four tags.
  [[nodiscard]] std::string print(const WordTable& words, const Tagset& tagset) const;

 private:
  static std::size_t slot(config::TagType type) noexcept {
    switch (type) {
      case config::TagType::Coarse: return 0;
      case config::TagType::Custom:
      case config::TagType::Fine: return 1;
      case config::TagType::Universal: return 2;
      case config::TagType::Induced: return 3;
    }
    return 1;
  }

  std::int64_t word_, lemma_, raw_;
  std::array<Pos, 4> tags_;
  std::optional<std::vector<std::int64_t>> categories_;
  std::string freebase_;
};

}  // namespace ccgi::data
