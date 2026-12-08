#pragma once

// Dependencies of a derivation (Chart.featureStructure, CCGdependencies,
// CoNLLdependencies): the feature structures of its categories are built
// bottom up, and every rule application fills some of their dependencies.

#include <vector>

#include "ccgi/ccg/ccgcat.hpp"
#include "ccgi/data/json_format.hpp"
#include "ccgi/data/sentence.hpp"
#include "ccgi/grammar/grammar.hpp"
#include "ccgi/parser/tree.hpp"

namespace ccgi::parser {

/// Gives every node of the tree its feature structure. `type` selects how
/// coordination is treated: as in CCGbank, or as a dependency tree under the
/// configured convention.
void feature_structure(Tree& tree, ccg::DepType type, const grammar::Grammar& grammar);

/// The dependencies that the rules below a node filled: [argument][head].
/// Stored in every node of the tree.
const ccg::DepRelTable& collect_dependencies(Tree& tree, int length);

/// Predicate-argument dependencies of a tree with feature structures.
[[nodiscard]] std::vector<data::PargDep> ccg_dependencies(Tree& tree, const data::Sentence& sentence,
                                                          const grammar::Grammar& grammar);

/// One dependency per token: the tree's CoNLL heads (which this computes,
/// moving the heads of the tree) and the dependencies filled along the way.
/// Tokens without one attach to the last word.
[[nodiscard]] std::vector<data::CoNLLDep> conll_dependencies(Tree& tree, const data::Sentence& sentence,
                                                             const grammar::Grammar& grammar);

}  // namespace ccgi::parser
