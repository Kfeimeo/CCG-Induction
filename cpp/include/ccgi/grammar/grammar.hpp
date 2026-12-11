#pragma once

// The grammar: categories, lexicon and rules (CCGInduction.grammar.Grammar).
//
// Categories are identified by the 64-bit value of their hash code, words and
// tags by the hash of their text; rules refer to both by id.
//
// A Grammar is not synchronised. Concurrent reads are safe; code that changes
// a grammar shared between threads has to serialise the changes.

#include <cstdint>
#include <filesystem>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>
#include <string_view>
#include <unordered_map>
#include <utility>

#include "ccgi/ccg/atoms.hpp"
#include "ccgi/ccg/category.hpp"
#include "ccgi/config/configuration.hpp"
#include "ccgi/data/sentence.hpp"
#include "ccgi/data/tagset.hpp"
#include "ccgi/data/word_table.hpp"
#include "ccgi/grammar/rule.hpp"
#include "ccgi/io/archive.hpp"
#include "ccgi/util/logger.hpp"

namespace ccgi::grammar {

/// Inconsistent grammar: hash conflict, unknown category, nothing induced.
class GrammarError : public std::runtime_error {
 public:
  using std::runtime_error::runtime_error;
};

/// A derivation step that cannot be built (Parser.FailedParsingAssertion).
class ParseFailure : public std::runtime_error {
 public:
  using std::runtime_error::runtime_error;
};

using CategorySet = std::set<ccg::Category>;
using RuleSet = std::set<Rule>;
/// The children of a rule: (B, -1) for unary rules, (B, C) for binary ones.
using Children = std::pair<std::int64_t, std::int64_t>;

struct ChildrenHash {
  [[nodiscard]] std::size_t operator()(const Children& c) const noexcept {
    std::uint64_t h = static_cast<std::uint64_t>(c.first) * 0x9E3779B97F4A7C15ULL;
    h ^= static_cast<std::uint64_t>(c.second) + 0xC2B2AE3D27D4EB4FULL + (h << 6) + (h >> 2);
    h ^= h >> 29;
    return static_cast<std::size_t>(h * 0xBF58476D1CE4E5B9ULL);
  }
};

class Grammar final : public data::GrammarSink {
 public:
  Grammar(const config::Configuration& configuration, data::Tagset& tagset, data::WordTable& words,
          util::Logger* logger = nullptr);

  [[nodiscard]] const config::Configuration& configuration() const noexcept { return *configuration_; }
  [[nodiscard]] data::Tagset& tagset() const noexcept { return *tagset_; }
  [[nodiscard]] data::WordTable& words() const noexcept { return *words_; }
  /// Atom names; shared by all copies of a grammar.
  [[nodiscard]] ccg::Atoms& atoms() const noexcept { return *atoms_; }

  // ---- symbols
  /// Id of a word or tag (Lex).
  std::int64_t lex(std::string_view word);
  /// Id of a category, registering it (NT), also for all its parts (NTRecursively).
  std::int64_t nt(const ccg::Category& category);
  std::int64_t nt_recursively(const ccg::Category& category);
  [[nodiscard]] const ccg::Category* find_category(std::int64_t id) const;
  [[nodiscard]] const ccg::Category& category(std::int64_t id) const;
  [[nodiscard]] const std::map<std::int64_t, ccg::Category>& categories() const noexcept { return categories_; }
  /// Text of a word, tag or category id (prettyCat); "null" when unknown.
  [[nodiscard]] std::string pretty(std::int64_t id) const;
  [[nodiscard]] std::string to_string(const ccg::Category& category) const { return category.to_string(*atoms_); }
  [[nodiscard]] std::optional<ccg::Category> parse(std::string_view text) const {
    return ccg::parse_category(text, *atoms_);
  }

  // ---- rules
  /// Adds A -> B. A TYPE_TOP rule is only created for S, N and complex categories.
  std::optional<Rule> create_rule(std::int64_t parent, std::int64_t child, RuleType type);
  /// Adds A -> B and resets what is known about its validity.
  Rule create_supervised_rule(std::int64_t parent, std::int64_t child, RuleType type);
  /// Adds A -> B C. Decides the head and whether the parent is a modifier.
  Rule create_rule(ccg::Category parent, const ccg::Category& left, const ccg::Category& right, RuleType type,
                   int arity);
  Rule create_rule(std::int64_t parent, std::int64_t left, std::int64_t right, RuleType type, RuleDirection head,
                   int arity);
  std::optional<Rule> get_rule(std::int64_t parent, std::int64_t child, RuleType type, bool create);

  /// The categories the manual lexicon gives the word of a token, whatever
  /// its case (LexicalToken.manualCategories); nullptr for other words.
  [[nodiscard]] const std::vector<std::string>* manual_categories(const data::LexicalToken& token) const;
  /// The same, read; nullopt for other words.
  [[nodiscard]] std::optional<CategorySet> manual_category_set(const data::LexicalToken& token) const;
  /// What the grammar has below the manual categories of that word.
  std::int64_t manual_terminal(const data::LexicalToken& token);
  [[nodiscard]] const RuleSet& rules(std::int64_t child) const { return rules(Children{child, -1}); }
  [[nodiscard]] const RuleSet& rules(std::int64_t left, std::int64_t right) const {
    return rules(Children{left, right});
  }
  [[nodiscard]] const RuleSet& rules(Children children) const;
  [[nodiscard]] std::map<Children, RuleSet>& all_rules() noexcept { return rules_; }
  [[nodiscard]] const std::map<Children, RuleSet>& all_rules() const noexcept { return rules_; }

  [[nodiscard]] Valid unary_check(std::int64_t parent, std::int64_t child) const;
  void set_unary_check(std::int64_t parent, std::int64_t child, Valid value) { unary_check_[{parent, child}] = value; }
  /// What is known about combining two categories (combine).
  [[nodiscard]] Valid combination(std::int64_t left, std::int64_t right) const;
  void set_combination(std::int64_t left, std::int64_t right, Valid value) { combination_check_[{left, right}] = value; }
  /// Records a binary rule together with the state of its pair of children.
  void add_combination(const Rule& rule, Valid value);

  // ---- lexicon
  /// Categories each tag may have, and those induced since the last incorporate_new_rules().
  [[nodiscard]] std::map<data::Pos, CategorySet>& lex_cats() noexcept { return lex_cats_; }
  [[nodiscard]] const std::map<data::Pos, CategorySet>& lex_cats() const noexcept { return lex_cats_; }
  [[nodiscard]] std::map<data::Pos, CategorySet>& new_lex_cats() noexcept { return new_lex_cats_; }
  [[nodiscard]] const std::map<data::Pos, CategorySet>& new_lex_cats() const noexcept { return new_lex_cats_; }

  /// Seeds the lexicon from the tag classes: nouns are N, verbs S, ...
  void init();
  /// Turns the newly induced categories into productions.
  void incorporate_new_rules();
  void create_type_raised_categories(const CategorySet& lexical_categories);

  /// Takes over what a thread-local copy learnt.
  void merge(const Grammar& local);
  /// From now on this (thread-local) grammar remembers the categories it
  /// registers, and adopt_categories hands them to the grammar it is a copy
  /// of: what cannot wait for merge().
  void track_new_categories() { track_categories_ = true; }
  void adopt_categories(Grammar& local);
  /// Writes all rules to FOLDER/file_name when verbose model printing is on.
  void print(std::string_view file_name) const;
  /// Writes categories, rules, lexicon and what is known about them; the
  /// tag set, words and atoms are not part of it.
  void save(io::ArchiveWriter& out) const;
  /// Replaces all of the above with what save() wrote.
  void load(io::ArchiveReader& in);
  [[nodiscard]] std::string rule_to_string(const Rule& rule) const;

  // ---- data::GrammarSink
  void punctuation_tag(std::string_view tag) override;
  std::int64_t supertag(std::string_view category, bool is_tag) override;

  bool initialized = false;
  bool first_prepare = true;  // nothing has been parsed yet
  std::int64_t top = 0;       // TOP
  std::int64_t s_nt = 0;      // S
  std::int64_t p_nt = 0;      // PP
  RuleSet required_rules;     // rules used by the parses kept for testing
  std::set<std::int64_t> learned_words;

 private:
  const config::Configuration* configuration_;
  data::Tagset* tagset_;
  data::WordTable* words_;
  util::Logger* logger_;
  std::shared_ptr<ccg::Atoms> atoms_;

  std::map<std::int64_t, ccg::Category> categories_;
  bool track_categories_ = false;
  std::vector<std::int64_t> new_categories_;
  std::map<Children, RuleSet> rules_;
  std::map<Children, Valid> unary_check_;
  // Asked for every pair of neighbouring categories while parsing; written in key order.
  std::unordered_map<Children, Valid, ChildrenHash> combination_check_;
  std::map<data::Pos, CategorySet> lex_cats_;
  std::map<data::Pos, CategorySet> new_lex_cats_;
  std::int64_t n_nt_ = 0;
  std::int64_t m_nt_ = 0;
  std::int64_t qp_nt_ = 0;
  std::int64_t conj_nt_ = 0;
};

}  // namespace ccgi::grammar
