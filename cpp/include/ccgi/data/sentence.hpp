#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "ccgi/config/configuration.hpp"
#include "ccgi/data/json_format.hpp"
#include "ccgi/data/lexical_token.hpp"
#include "ccgi/data/tagset.hpp"
#include "ccgi/data/word_table.hpp"

namespace ccgi::data {

/// What reading a corpus changes in the grammar. The grammar implements this;
/// the data layer only reports the events.
class GrammarSink {
 public:
  virtual ~GrammarSink() = default;
  /// A punctuation mark became its own tag: it needs an atomic category of
  /// that name and a production from it.
  virtual void punctuation_tag(std::string_view tag) = 0;
  /// The id of a category a token is restricted to. `is_tag` says the name is
  /// a known tag and stands for the atomic category of that name.
  virtual std::int64_t supertag(std::string_view category, bool is_tag) = 0;
};

/// Everything a sentence needs while it is being read.
struct ReadContext {
  const config::Configuration& configuration;
  Tagset& tagset;
  WordTable& words;
  GrammarSink* grammar = nullptr;  // may be absent when no category is involved
};

/// A sentence: its tokens with and without punctuation
/// (CCGInduction.data.Sentence).
class Sentence {
 public:
  explicit Sentence(const config::Configuration& configuration)
      : ignore_punctuation_(configuration.ignore_punctuation), tag_type_(configuration.tag_type) {}

  /// Appends a token from one CoNLL line: index, word, lemma, coarse tag,
  /// fine tag[, universal tag][, entity id].
  void add_word(std::string_view conll_line, const ReadContext& context);
  /// Appends a token from a JSON word. Missing coarse and universal tags are
  /// set to "_" in `word`, as the reference does.
  void add_word(JsonWord& word, std::string_view fbid, const ReadContext& context);

  /// Locates the first and last non-punctuation token.
  void compute_first_and_last(const Tagset& tagset);
  /// Recomputes which tokens are punctuation after tags changed.
  void refactor_punctuation(const Tagset& tagset);

  /// Number of tokens the parser sees: all of them, or only the
  /// non-punctuation ones when punctuation is ignored.
  [[nodiscard]] int length() const noexcept;
  [[nodiscard]] int length_no_punct() const noexcept { return static_cast<int>(no_punct_.size()); }
  [[nodiscard]] int length_with_punct() const noexcept { return static_cast<int>(tokens_.size()); }

  [[nodiscard]] const LexicalToken& get(int index) const;
  [[nodiscard]] LexicalToken& get(int index);
  [[nodiscard]] const LexicalToken& get_with_punct(int index) const { return tokens_.at(static_cast<std::size_t>(index)); }
  [[nodiscard]] LexicalToken& get_with_punct(int index) { return tokens_.at(static_cast<std::size_t>(index)); }
  [[nodiscard]] const LexicalToken& get_no_punct(int index) const;

  /// The tag of token `index` in the experiment's tag scheme.
  [[nodiscard]] Pos tag(int index) const { return get(index).tag(tag_type_); }
  [[nodiscard]] std::vector<Pos> tags() const;
  [[nodiscard]] std::vector<Pos> tags_with_punct() const;

  /// "TAG TAG ... " over the tokens the parser sees.
  [[nodiscard]] std::string as_tags(const Tagset& tagset) const;
  /// "TAG TAG ... " of fine tags over all tokens.
  [[nodiscard]] std::string with_punctuation(const Tagset& tagset) const;
  /// "word word ... " for tokens first..last (inclusive).
  [[nodiscard]] std::string as_words(const WordTable& words, int first, int last) const;
  [[nodiscard]] std::string as_words(const WordTable& words) const { return as_words(words, 0, length() - 1); }
  /// "< word TAG > < word TAG > ... ".
  [[nodiscard]] std::string to_string(const WordTable& words, const Tagset& tagset) const;
  [[nodiscard]] std::string sub_string(int first, int last, const WordTable& words, const Tagset& tagset) const;
  /// One line per token (see LexicalToken::print) followed by an empty line.
  [[nodiscard]] std::string print(const WordTable& words, const Tagset& tagset) const;

  [[nodiscard]] bool is_question() const noexcept { return question_; }
  [[nodiscard]] bool is_statement() const noexcept { return statement_; }

  /// Fills `json` from the tokens unless the sentence came from JSON already.
  void create_json(const WordTable& words, const Tagset& tagset,
                   const std::vector<std::optional<std::vector<std::string>>>* categories = nullptr);

  int id = 0;
  int first_word = -1;
  int last_word = 0;
  std::optional<JsonSentence> json;      // the JSON object the sentence was read from
  std::optional<std::string> auto_parse;  // the AUTO derivation it was read from

 private:
  void append(LexicalToken token, const Tagset& tagset);

  bool ignore_punctuation_;
  config::TagType tag_type_;
  std::vector<LexicalToken> tokens_;       // every token
  std::vector<std::size_t> no_punct_;      // positions of the non-punctuation tokens
  bool statement_ = false;
  bool question_ = false;
};

}  // namespace ccgi::data
