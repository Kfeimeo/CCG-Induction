#include "ccgi/grammar/rule.hpp"

#include <array>

namespace ccgi::grammar {

namespace {
constexpr std::array<std::string_view, kRuleTypeCount> kRuleTypeNames{
    "BW_PUNCT",     "BW_COMPOSE",  "BW_2_COMPOSE", "BW_3_COMPOSE", "BW_4_COMPOSE",  "BW_5_COMPOSE",
    "BW_XCOMPOSE",  "BW_CONJOIN",  "BW_APPLY",     "BW_TYPERAISE", "PRODUCTION",    "FW_TYPERAISE",
    "FW_APPLY",     "FW_CONJOIN",  "FW_COMPOSE",   "FW_2_COMPOSE", "FW_3_COMPOSE",  "FW_4_COMPOSE",
    "FW_5_COMPOSE", "FW_XCOMPOSE", "FW_PUNCT",     "TYPE_CHANGE",  "TYPE_TOP",      "LEX",
    "NULL",         "FW_TYPECHANGE", "BW_TYPECHANGE", "FW_SUBSTITUTION"};
}  // namespace

std::string_view to_string(RuleType type) noexcept { return kRuleTypeNames[static_cast<std::size_t>(type)]; }

std::optional<RuleType> rule_type_from_string(std::string_view name) noexcept {
  for (std::size_t i = 0; i < kRuleTypeNames.size(); ++i) {
    if (kRuleTypeNames[i] == name) {
      return static_cast<RuleType>(i);
    }
  }
  return std::nullopt;
}

std::string_view to_string(RuleDirection direction) noexcept {
  switch (direction) {
    case RuleDirection::Left:
      return "Left";
    case RuleDirection::Right:
      return "Right";
    case RuleDirection::None:
      break;
  }
  return "None";
}

std::string_view to_string(Valid value) noexcept {
  switch (value) {
    case Valid::Valid:
      return "Valid";
    case Valid::Invalid:
      return "Invalid";
    case Valid::Unknown:
      return "Unknown";
    case Valid::Unused:
      return "Unused";
  }
  return "Unknown";
}

}  // namespace ccgi::grammar
