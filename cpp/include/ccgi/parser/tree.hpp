#pragma once

// A single derivation (CCGInduction.grammar.Tree): read from the AUTO
// format here, later also the best parses of a chart.

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <string_view>

#include "ccgi/ccg/category.hpp"
#include "ccgi/ccg/ccgcat.hpp"
#include "ccgi/ccg/dependencies.hpp"
#include "ccgi/config/configuration.hpp"
#include "ccgi/grammar/grammar.hpp"
#include "ccgi/grammar/rule.hpp"

namespace ccgi::parser {

struct Tree {
  std::unique_ptr<Tree> left;
  std::unique_ptr<Tree> right;
  std::optional<grammar::Rule> rule;  // absent for the tag or word under a lexical category
  std::int64_t category = -1;         // the parent of the rule; of a leaf, its tag or word
  grammar::RuleType type = grammar::RuleType::NULL_RULE;  // what the normal form sees, cf. ChartItem
  int arity = 0;
  int head_index = -1;  // position of the head word
  double prob = 0;
  int x = -1;  // span; a leaf has none
  int y = -1;

  // Filled by feature_structure() and the dependency extraction.
  ccg::CatPtr ccgcat;
  ccg::DepRelTable dep_rel;

  /// " ( category|type|arity children ) "
  [[nodiscard]] std::string to_string(const grammar::Grammar& grammar) const;
};

/// Reads a derivation. Its categories and the rules it uses are added to the
/// grammar; a binary step no combinator explains raises ParseFailure.
[[nodiscard]] std::unique_ptr<Tree> tree_from_auto(std::string_view derivation, grammar::Grammar& grammar);

/// Moves the heads to where a convention for dependency trees puts them:
/// coordination follows `style`, a type-raised functor is not a head.
void compute_conll_heads(Tree& tree, config::CoNLLDependency style);

}  // namespace ccgi::parser
