#pragma once

// Grammar rules (CCGInduction.grammar.Rule, Unary, Binary, Rule_Type,
// Rule_Direction, valid).

#include <compare>
#include <cstdint>
#include <optional>
#include <string_view>

namespace ccgi::grammar {

/// How a rule builds its parent. The order is the Java enum's.
enum class RuleType {
  BW_PUNCT,      // X PUNC -> X
  BW_COMPOSE,    // Y\Z X\Y -> X\Z
  BW_2_COMPOSE,
  BW_3_COMPOSE,
  BW_4_COMPOSE,
  BW_5_COMPOSE,
  BW_XCOMPOSE,   // Y/Z X\Y -> X/Z
  BW_CONJOIN,    // X X[conj] -> X
  BW_APPLY,      // Y X\Y -> X
  BW_TYPERAISE,  // N -> S\(S/N)
  PRODUCTION,    // category -> tag or word
  FW_TYPERAISE,  // N -> S/(S\N)
  FW_APPLY,      // X/Y Y -> X
  FW_CONJOIN,    // conj X -> X[conj]
  FW_COMPOSE,    // X/Y Y/Z -> X/Z
  FW_2_COMPOSE,
  FW_3_COMPOSE,
  FW_4_COMPOSE,
  FW_5_COMPOSE,
  FW_XCOMPOSE,   // X/Y Y\Z -> X\Z
  FW_PUNCT,      // PUNC X -> X
  TYPE_CHANGE,
  TYPE_TOP,      // TOP -> X
  LEX,
  NULL_RULE,     // Java: NULL
  FW_TYPECHANGE,
  BW_TYPECHANGE,
  FW_SUBSTITUTION,
};
inline constexpr int kRuleTypeCount = 28;
[[nodiscard]] std::string_view to_string(RuleType type) noexcept;
[[nodiscard]] std::optional<RuleType> rule_type_from_string(std::string_view name) noexcept;
[[nodiscard]] constexpr bool is_type_raising(RuleType type) noexcept {
  return type == RuleType::FW_TYPERAISE || type == RuleType::BW_TYPERAISE;
}

/// Which child is the head.
enum class RuleDirection { Left, Right, None };
[[nodiscard]] std::string_view to_string(RuleDirection direction) noexcept;

/// What is known about a rule or a pair of categories.
enum class Valid { Valid, Invalid, Unknown, Unused };
[[nodiscard]] std::string_view to_string(Valid value) noexcept;
/// The stronger of two states: Valid > Invalid > Unused > Unknown.
[[nodiscard]] constexpr Valid stronger(Valid one, Valid two) noexcept {
  for (const Valid v : {Valid::Valid, Valid::Invalid, Valid::Unused}) {
    if (one == v || two == v) {
      return v;
    }
  }
  return Valid::Unknown;
}

/// A -> B (unary) or A -> B C (binary). Categories and words are 64-bit ids.
struct Rule {
  std::int64_t a = 0;
  std::int64_t b = 0;
  std::int64_t c = -1;  // unary rules have no right child
  RuleType type = RuleType::NULL_RULE;
  int n = 1;      // number of children
  int arity = 0;  // composition arity (binary)
  RuleDirection head = RuleDirection::None;

  [[nodiscard]] static constexpr Rule unary(std::int64_t parent, std::int64_t child, RuleType type) noexcept {
    return Rule{parent, child, -1, type, 1, 0, RuleDirection::None};
  }
  [[nodiscard]] static constexpr Rule binary(std::int64_t parent, std::int64_t left, std::int64_t right,
                                             RuleType type, int arity, RuleDirection head) noexcept {
    return Rule{parent, left, right, type, 2, arity, head};
  }
  [[nodiscard]] constexpr bool is_binary() const noexcept { return n == 2; }
  friend constexpr auto operator<=>(const Rule&, const Rule&) = default;
};

}  // namespace ccgi::grammar
