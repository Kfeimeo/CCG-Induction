#pragma once

// How two categories combine: the rule-creating half of
// CCGInduction.parser.InductionParser.

#include <optional>

#include "ccgi/ccg/category.hpp"
#include "ccgi/config/configuration.hpp"
#include "ccgi/grammar/grammar.hpp"

namespace ccgi::grammar {

/// The rule that combines `left` and `right` under a parse action, added to
/// the grammar; nothing when they do not combine. Throws ParseFailure for the
/// pairs the reference gives up on.
std::optional<Rule> induce_rule(Grammar& grammar, config::Action action, const ccg::Category& left,
                                const ccg::Category& right);

/// May the two categories be combined? Consults what the grammar knows and
/// tries to create a rule for a pair it has not seen (canCombine).
bool can_combine(Grammar& grammar, std::int64_t left, std::int64_t right, config::Action action);

/// The rule for a treebank production parent -> left right. Throws
/// ParseFailure when the production cannot be explained.
Rule create_supervised_rule(Grammar& grammar, const ccg::Category& parent, const ccg::Category& left,
                            const ccg::Category& right);

/// The unary rule parent -> child: type-raising, TOP, or a type change.
Rule create_unary_induction_rule(Grammar& grammar, const ccg::Category& parent, const ccg::Category& child);

}  // namespace ccgi::grammar
