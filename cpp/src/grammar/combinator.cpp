#include "ccgi/grammar/combinator.hpp"

#include <string>

namespace ccgi::grammar {

using ccg::Category;
using ccg::Direction;
using config::Action;

namespace {

// One attempt to combine two categories. `parent` is only given for treebank
// productions (Action::Supervised), where it decides which rule applies.
class Attempt {
 public:
  Attempt(Grammar& grammar, Action action, const Category* parent, const Category& left, const Category& right)
      : grammar_(grammar),
        action_(action),
        supervised_(action == Action::Supervised),
        parent_(parent),
        left_(left),
        right_(right) {}

  std::optional<Rule> run() {
    if (!supervised_) {
      // No [punct, conj] and no [conj, punct]
      if (left_.direction() == Direction::None && is_punctuation(left_) && ccg::is_conj(right_)) {
        return std::nullopt;
      }
      if (left_.direction() == Direction::None && ccg::is_conj(left_) && is_punctuation(right_)) {
        return std::nullopt;
      }
      // X[conj] is always the right child
      if (left_.has_conj) {
        return std::nullopt;
      }
    }
    using Step = std::optional<Rule> (Attempt::*)();
    for (const Step step : {&Attempt::fw_conjoin, &Attempt::bw_conjoin, &Attempt::fw_punct, &Attempt::bw_punct,
                            &Attempt::fw_apply, &Attempt::bw_apply, &Attempt::fw_compose, &Attempt::fw_xcompose,
                            &Attempt::bw_compose, &Attempt::bw_xcompose}) {
      if (auto rule = (this->*step)()) {
        return rule;
      }
    }
    if (auto rule = gen_compose()) {
      return rule;
    }
    if (supervised_) {
      if (auto rule = substitution()) {
        return rule;
      }
      return type_change();
    }
    invalid();
    return std::nullopt;
  }

 private:
  [[nodiscard]] bool is_punctuation(const Category& c) const { return grammar_.atoms().is_punctuation(c.atom()); }
  [[nodiscard]] const Category& parent() const {
    if (parent_ == nullptr) {
      throw ParseFailure("a treebank production needs its parent category");
    }
    return *parent_;
  }
  [[nodiscard]] bool soft(const Category& a, const Category& b) const { return ccg::soft_equality(&a, &b); }
  // Composition is switched off (B0) or limited to modifiers as primary functors (B1Mod, B2Mod).
  [[nodiscard]] bool composition_allowed(bool primary_modifier, bool secondary_modifier) const {
    if (action_ == Action::B0) {
      return false;
    }
    if (action_ == Action::B1Mod || action_ == Action::B2Mod) {
      return primary_modifier && !secondary_modifier;
    }
    return true;
  }

  Rule add(Category result, RuleType type, int arity, Valid state) {
    const Rule rule = grammar_.create_rule(std::move(result), left_, right_, type, arity);
    grammar_.add_combination(rule, state);
    return rule;
  }
  void invalid() { grammar_.set_combination(grammar_.nt(left_), grammar_.nt(right_), Valid::Invalid); }

  // conj X -> X[conj]
  std::optional<Rule> fw_conjoin() {
    // conj conj\conj is not coordination
    if (ccg::is_conj(left_.arg()) || ccg::is_conj(right_.arg())) {
      return std::nullopt;
    }
    // conj X[conj] is allowed, as in "X , and X"
    if ((right_.has_conj && ccg::is_conj(left_)) || (ccg::is_conj(left_) && !ccg::is_conj(right_)) ||
        (supervised_ && parent().has_conj)) {
      if (!supervised_) {
        Category result = right_;
        result.has_conj = true;
        return add(std::move(result), RuleType::FW_CONJOIN, 0, Valid::Unused);
      }
      // The treebank sometimes turns a possible conjunction into punctuation.
      if (!parent().has_conj || !ccg::soft_equality_no_conj(parent(), right_)) {
        return std::nullopt;
      }
      return add(parent(), RuleType::FW_CONJOIN, 0, Valid::Unused);
    }
    return std::nullopt;
  }

  // X X[conj] -> X
  std::optional<Rule> bw_conjoin() {
    if (right_.has_conj && right_.equals_without_conj(left_)) {
      return add(supervised_ ? parent() : left_, RuleType::BW_CONJOIN, 0, Valid::Unused);
    }
    return std::nullopt;
  }

  // PUNC X -> X
  std::optional<Rule> fw_punct() {
    if (!is_punctuation(left_)) {
      return std::nullopt;
    }
    if (supervised_) {
      // A parent that differs from the child, or loses its features, is a type change.
      if (!ccg::soft_equality_no_conj(parent(), right_) || (!parent().has_feat() && right_.has_feat())) {
        return std::nullopt;
      }
      return add(parent(), RuleType::FW_PUNCT, 0, Valid::Unused);
    }
    if (right_.has_conj) {
      return std::nullopt;
    }
    return add(right_, RuleType::FW_PUNCT, 0, Valid::Unused);
  }

  // X PUNC -> X
  std::optional<Rule> bw_punct() {
    if (!is_punctuation(right_)) {
      return std::nullopt;
    }
    if (supervised_ && !(parent() == left_)) {
      return std::nullopt;
    }
    return add(supervised_ ? parent() : left_, RuleType::BW_PUNCT, 0, Valid::Unused);
  }

  // X/Y Y -> X
  std::optional<Rule> fw_apply() {
    if (supervised_) {
      if (left_.direction() == Direction::FW && ccg::soft_equality(left_.arg(), &right_) &&
          ccg::soft_equality(parent_, left_.res())) {
        return add(parent(), RuleType::FW_APPLY, 0, Valid::Valid);
      }
    } else if (!left_.has_conj && left_.direction() == Direction::FW && *left_.arg() == right_) {
      return add(*left_.res(), RuleType::FW_APPLY, 0, Valid::Unused);
    }
    return std::nullopt;
  }

  // Y X\Y -> X
  std::optional<Rule> bw_apply() {
    if (supervised_) {
      if (right_.direction() == Direction::BW && ccg::soft_equality(right_.arg(), &left_) &&
          ccg::soft_equality(parent_, right_.res())) {
        return add(parent(), RuleType::BW_APPLY, 0, Valid::Valid);
      }
    } else if (right_.direction() == Direction::BW && *right_.arg() == left_) {
      if (left_.has_conj || right_.has_conj) {
        return std::nullopt;
      }
      return add(*right_.res(), RuleType::BW_APPLY, 0, Valid::Unused);
    }
    return std::nullopt;
  }

  // X/Y Y/Z -> X/Z
  std::optional<Rule> fw_compose() {
    const bool shape = left_.direction() == Direction::FW && right_.direction() == Direction::FW;
    if (supervised_) {
      if (shape && soft(*left_.arg(), *right_.res()) && soft(parent(), left_.res()->forward(*right_.arg()))) {
        return add(parent(), RuleType::FW_COMPOSE, 1, Valid::Valid);
      }
      return std::nullopt;
    }
    if (left_.has_conj || right_.has_conj || !composition_allowed(left_.modifier, right_.modifier)) {
      return std::nullopt;
    }
    if (shape && *left_.arg() == *right_.res()) {
      return add(left_.res()->forward(*right_.arg()), RuleType::FW_COMPOSE, 1, Valid::Unused);
    }
    return std::nullopt;
  }

  // X/Y Y\Z -> X\Z
  std::optional<Rule> fw_xcompose() {
    const bool shape = left_.direction() == Direction::FW && right_.direction() == Direction::BW;
    if (supervised_) {
      if (shape && soft(*left_.arg(), *right_.res()) && soft(parent(), left_.res()->backward(*right_.arg()))) {
        return add(parent(), RuleType::FW_XCOMPOSE, 1, Valid::Valid);
      }
      return std::nullopt;
    }
    if (left_.has_conj || right_.has_conj || !composition_allowed(left_.modifier, right_.modifier)) {
      return std::nullopt;
    }
    // X/X X\X is not handled
    if (shape && *left_.arg() == *left_.res() && *right_.arg() == *right_.res() && *left_.arg() == *right_.arg()) {
      return std::nullopt;
    }
    // Only a modifier may cross-compose into a modifier
    if (shape && *left_.arg() == *right_.res() && (left_.modifier || !right_.modifier)) {
      return add(left_.res()->backward(*right_.arg()), RuleType::FW_XCOMPOSE, 1, Valid::Unused);
    }
    return std::nullopt;
  }

  // Y\Z X\Y -> X\Z
  std::optional<Rule> bw_compose() {
    const bool shape = left_.direction() == Direction::BW && right_.direction() == Direction::BW;
    if (supervised_) {
      if (shape && soft(*left_.res(), *right_.arg()) && soft(parent(), right_.res()->backward(*left_.arg()))) {
        return add(parent(), RuleType::BW_COMPOSE, 1, Valid::Valid);
      }
      return std::nullopt;
    }
    if (left_.has_conj || right_.has_conj || !composition_allowed(right_.modifier, left_.modifier)) {
      return std::nullopt;
    }
    if (shape && *left_.res() == *right_.arg()) {
      return add(right_.res()->backward(*left_.arg()), RuleType::BW_COMPOSE, 1, Valid::Unused);
    }
    return std::nullopt;
  }

  // Y/Z X\Y -> X/Z
  std::optional<Rule> bw_xcompose() {
    const bool shape = left_.direction() == Direction::FW && right_.direction() == Direction::BW;
    if (supervised_) {
      if (shape && soft(*left_.res(), *right_.arg()) && soft(parent(), right_.res()->forward(*left_.arg()))) {
        return add(parent(), RuleType::BW_XCOMPOSE, 1, Valid::Valid);
      }
      return std::nullopt;
    }
    if (left_.has_conj || right_.has_conj || !composition_allowed(right_.modifier, left_.modifier)) {
      return std::nullopt;
    }
    if (shape && *left_.res() == *right_.arg() && (right_.modifier || !left_.modifier)) {
      return add(right_.res()->forward(*left_.arg()), RuleType::BW_XCOMPOSE, 1, Valid::Unused);
    }
    return std::nullopt;
  }

  // X/Y (Y|Z1)|..|Zn and its mirror image.
  std::optional<Rule> gen_compose() {
    if (action_ == Action::B0 || action_ == Action::B1 || action_ == Action::B1Mod || action_ == Action::B1ModTR) {
      return std::nullopt;
    }
    std::optional<Category> forward;
    if (left_.direction() == Direction::FW) {
      forward = ccg::generalized_composition(left_, right_, true, 1, 100, supervised_);
    }
    std::optional<Category> backward;
    if (right_.direction() == Direction::BW) {
      backward = ccg::generalized_composition(left_, right_, false, 1, 100, supervised_);
    }
    if (!forward && !backward) {
      invalid();
      return std::nullopt;
    }

    std::optional<Category> result;
    bool is_forward = false;
    int arity = 0;
    if (supervised_) {
      if (ccg::soft_equality(parent_, forward ? &*forward : nullptr)) {
        is_forward = true;
        arity = forward->composition_arity;
      } else if (ccg::soft_equality(parent_, backward ? &*backward : nullptr)) {
        arity = backward->composition_arity;
      } else {
        return std::nullopt;
      }
      result = parent();
    } else {
      if (left_.has_conj || right_.has_conj) {
        return std::nullopt;
      }
      const bool restricted =
          action_ == Action::B1ModTR || action_ == Action::B2ModTR || action_ == Action::B3Mod_B2TR_B0Else;
      const Category& candidate = forward ? *forward : *backward;
      const bool primary_modifier = forward ? left_.modifier : right_.modifier;
      const bool secondary_modifier = forward ? right_.modifier : left_.modifier;
      if ((action_ == Action::B2Mod && (!primary_modifier || secondary_modifier)) ||
          (restricted && secondary_modifier)) {
        return std::nullopt;
      }
      if ((action_ == Action::B3Mod_B2TR_B0Else && primary_modifier && candidate.composition_arity <= 3) ||
          candidate.composition_arity <= 2) {
        result = candidate;
        arity = candidate.composition_arity;
        is_forward = forward.has_value();
      }
    }
    if (!result) {
      invalid();
      return std::nullopt;
    }
    static constexpr RuleType kForward[] = {RuleType::FW_2_COMPOSE, RuleType::FW_3_COMPOSE, RuleType::FW_4_COMPOSE,
                                            RuleType::FW_5_COMPOSE};
    static constexpr RuleType kBackward[] = {RuleType::BW_2_COMPOSE, RuleType::BW_3_COMPOSE,
                                             RuleType::BW_4_COMPOSE, RuleType::BW_5_COMPOSE};
    if (arity < 2 || arity > 5) {
      throw ParseFailure("Invalid arity: " + std::to_string(result->composition_arity) + "\t" +
                         grammar_.to_string(left_) + "\t" + grammar_.to_string(right_));
    }
    const RuleType type = (is_forward ? kForward : kBackward)[arity - 2];
    const int rule_arity = result->composition_arity;
    return add(std::move(*result), type, rule_arity, supervised_ ? Valid::Valid : Valid::Unused);
  }

  // Y|Z (X\Y)|Z -> X|Z
  std::optional<Rule> substitution() {
    if (left_.res() != nullptr && right_.res() != nullptr && right_.res()->arg() != nullptr &&
        ccg::soft_equality(left_.res(), right_.res()->arg()) &&
        soft(parent(), right_.res()->res()->forward(*left_.arg()))) {
      return add(parent(), RuleType::FW_SUBSTITUTION, 1, Valid::Unused);
    }
    return std::nullopt;
  }

  // Whatever the treebank does that no combinator explains.
  std::optional<Rule> type_change() {
    RuleType type = RuleType::FW_TYPECHANGE;  // also the catch-all
    if (ccg::is_conj(left_) && (!soft(parent(), right_) || (!parent().has_feat() && right_.has_feat()))) {
      type = RuleType::FW_TYPECHANGE;
    } else if (ccg::is_conj(right_) && (!soft(parent(), left_) || (!parent().has_feat() && left_.has_feat()))) {
      type = RuleType::BW_TYPECHANGE;
    } else if (!ccg::is_conj(left_) && ccg::is_conj(right_)) {
      type = RuleType::BW_TYPECHANGE;
    }
    return add(parent(), type, 0, Valid::Unused);
  }

  Grammar& grammar_;
  Action action_;
  bool supervised_;
  const Category* parent_;
  const Category& left_;
  const Category& right_;
};

}  // namespace

std::optional<Rule> induce_rule(Grammar& grammar, Action action, const Category& left, const Category& right) {
  return Attempt(grammar, action, nullptr, left, right).run();
}

bool can_combine(Grammar& grammar, std::int64_t left, std::int64_t right, Action action) {
  const bool testing = action == Action::Test || action == Action::SupervisedTest;
  switch (grammar.combination(left, right)) {
    case Valid::Unused:
      return !testing;
    case Valid::Valid:
      return true;
    case Valid::Invalid:
      return false;
    case Valid::Unknown: {
      if (testing) {
        return false;
      }
      // Copies: creating the rule adds categories to the table the references point into.
      const Category l = grammar.category(left);
      const Category r = grammar.category(right);
      return induce_rule(grammar, action, l, r).has_value();
    }
  }
  return false;
}

Rule create_supervised_rule(Grammar& grammar, const Category& parent, const Category& left, const Category& right) {
  const std::optional<Rule> rule = Attempt(grammar, Action::Supervised, &parent, left, right).run();
  if (!rule) {
    grammar.nt_recursively(parent);
    throw ParseFailure("Null Rule:\t" + grammar.to_string(parent) + "\t" + grammar.to_string(left) + "\t" +
                       grammar.to_string(right));
  }
  // The rule decides whether the parent is a modifier; apart from that the
  // production must come out as it went in.
  Category expected = parent;
  expected.modifier = grammar.category(rule->a).modifier;
  grammar.nt_recursively(expected);
  if (grammar.category(rule->a) == expected && left == grammar.category(rule->b) &&
      right == grammar.category(rule->c)) {
    return *rule;
  }
  throw ParseFailure("Parent categories do not match: " + grammar.to_string(grammar.category(rule->a)) + "\t" +
                     grammar.to_string(parent) + "\n" + grammar.rule_to_string(*rule));
}

Rule create_unary_induction_rule(Grammar& grammar, const Category& parent, const Category& child) {
  RuleType type = RuleType::TYPE_CHANGE;
  // Type-raising: T/(T\X) -> X
  if (parent.res() != nullptr && parent.arg() != nullptr && parent.arg()->res() != nullptr &&
      *parent.res() == *parent.arg()->res() && *parent.arg()->arg() == child) {
    type = parent.direction() == Direction::FW ? RuleType::FW_TYPERAISE : RuleType::BW_TYPERAISE;
  } else if (parent.atom() == ccg::atom::TOP) {
    type = RuleType::TYPE_TOP;
  }
  const std::int64_t a = grammar.nt(parent);
  const std::int64_t b = grammar.nt(child);
  return grammar.create_supervised_rule(a, b, type);
}

}  // namespace ccgi::grammar
