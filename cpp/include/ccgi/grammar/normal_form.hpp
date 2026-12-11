#pragma once

// Normal form constraints on derivations (CCGInduction.grammar.NF, after
// Hockenmaier and Bisk 2010) and the limits a parse action puts on
// composition (Grammar.LimitParsingPower).

#include "ccgi/config/configuration.hpp"
#include "ccgi/grammar/rule.hpp"

namespace ccgi::grammar {

/// May a constituent built by `previous` undergo the unary rule `current`?
[[nodiscard]] bool unary_normal_form(config::NormalForm form, RuleType previous, RuleType current) noexcept;

/// May children built by `left` and `right` (with those composition arities)
/// be combined by a rule of type `parent`?
[[nodiscard]] bool binary_normal_form(config::NormalForm form, RuleType parent, int parent_arity, RuleType left,
                                      int left_arity, RuleType right, int right_arity) noexcept;

/// Restrictions of the parse action on application and composition: what the
/// children were built by and whether their categories are modifiers.
[[nodiscard]] bool within_parsing_power(config::Action action, RuleType left_history, bool left_modifier,
                                        RuleType right_history, bool right_modifier, RuleType rule) noexcept;

}  // namespace ccgi::grammar
