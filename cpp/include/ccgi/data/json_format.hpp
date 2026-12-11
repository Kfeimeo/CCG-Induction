#pragma once

// The JSON sentence format (CCGInduction.data.JSON.*): one object per line
// holding the words of a sentence and, optionally, entities and parses.

#include <filesystem>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace ccgi::data {

class JsonError : public std::runtime_error {
 public:
  using std::runtime_error::runtime_error;
};

struct JsonEntity {
  int index = 0;         // word the entity annotates
  double score = 0;      // entity resolver's score
  std::optional<std::string> entity;  // Freebase id
  friend bool operator==(const JsonEntity&, const JsonEntity&) = default;
};

struct JsonWord {
  std::optional<std::string> ner, word, lemma, cluster, pos, cpos, upos;
  std::optional<std::vector<std::optional<std::string>>> supertags;
  friend bool operator==(const JsonWord&, const JsonWord&) = default;
};

/// A predicate-argument dependency.
struct PargDep {
  std::optional<std::string> category;
  int slot = 0;
  int dependent = 0;
  int head = 0;
  std::optional<std::string> bounded;
  friend bool operator==(const PargDep&, const PargDep&) = default;
};

/// A CoNLL style dependency; `index` and `head` are 1-based.
struct CoNLLDep {
  int index = 0;
  int head = 0;
  std::optional<std::string> label;
  friend bool operator==(const CoNLLDep&, const CoNLLDep&) = default;
};

struct JsonParse {
  std::optional<std::string> syn_par;  // AUTO format derivation
  std::optional<std::vector<std::optional<PargDep>>> dep_parse;
  std::optional<std::vector<std::optional<CoNLLDep>>> conll_parse;
  double score = 0;
  friend bool operator==(const JsonParse&, const JsonParse&) = default;
};

struct JsonSentence {
  std::optional<std::vector<JsonEntity>> entities;
  std::optional<std::vector<JsonWord>> words;
  std::optional<std::vector<JsonParse>> syn_pars;
  std::optional<std::vector<JsonParse>> gold_syn_pars;
  std::optional<std::string> sentence;
  double parses = 0;
  std::optional<std::vector<std::string>> answer_subset;
  std::optional<int> bounded_var_count, free_var_count, free_entity_count, foreign_entity_count, negation_count;

  /// Parses one JSON object; unknown members are ignored.
  static JsonSentence parse(std::string_view json);

  /// Serialises with the member order and number format of the reference.
  /// Like the reference, this first moves the lemma of number words into
  /// their word form, so it changes the object.
  std::string to_string();
  /// The object as it is (what Gson writes).
  [[nodiscard]] std::string to_json() const;

  /// The Freebase id annotated on word `index`, or "".
  [[nodiscard]] std::string fbid_for_entity(int index) const;

  /// Number of words whose universal tag is not ".".
  [[nodiscard]] int length_no_punct() const;

  [[nodiscard]] bool empty() const { return !words || words->empty(); }

  /// Reads a file with one JSON sentence per line.
  static std::vector<JsonSentence> read_json(const std::filesystem::path& file);

  /// The derivations of an AUTO file with the words and tags of their leaves
  /// (JSONFormat.readAUTO); lines that do not start a derivation are skipped.
  static std::vector<JsonSentence> read_auto(const std::filesystem::path& file);
  /// Converts a CoNLL file (blank line between sentences). `with_upos` says
  /// whether a universal tag column follows the fine tag column.
  static std::vector<JsonSentence> read_conll(const std::filesystem::path& file, bool with_upos);

  /// Dependencies of a sentence in the textual formats of the evaluation tools.
  [[nodiscard]] std::string parg_string(const std::vector<PargDep>& deps) const;
  [[nodiscard]] std::string conll_string(const std::vector<CoNLLDep>& deps) const;
};

}  // namespace ccgi::data
