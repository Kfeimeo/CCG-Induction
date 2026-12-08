#include "ccgi/grammar/normal_form.hpp"

namespace ccgi::grammar {

namespace {

using config::Action;
using config::NormalForm;

// Compositions the constraints speak about: arity 1 to 3.
constexpr bool fw_compose(RuleType t) noexcept {
  return t == RuleType::FW_COMPOSE || t == RuleType::FW_XCOMPOSE || t == RuleType::FW_2_COMPOSE ||
         t == RuleType::FW_3_COMPOSE;
}
constexpr bool bw_compose(RuleType t) noexcept {
  return t == RuleType::BW_COMPOSE || t == RuleType::BW_XCOMPOSE || t == RuleType::BW_2_COMPOSE ||
         t == RuleType::BW_3_COMPOSE;
}

// Constraint 1: the output of >Bn (n>=1) cannot be the primary functor of >Bm (m<=1).
// Constraint 2: the output of >B1 cannot be the primary functor of >Bn (n>=1).
// Constraint 3: the output of >Bm cannot be the secondary functor of >Bn (n>m).
// Likewise for the backward rules.
bool eisner(RuleType a, int aa, RuleType b, int ba, RuleType c, int ca) noexcept {
  if (b == RuleType::LEX || c == RuleType::LEX) {
    return false;
  }
  switch (a) {
    case RuleType::FW_APPLY:
      return !fw_compose(b);
    case RuleType::FW_COMPOSE:
    case RuleType::FW_XCOMPOSE:
    case RuleType::FW_2_COMPOSE:
    case RuleType::FW_3_COMPOSE:
      if (fw_compose(b) && (aa == 1 || (ba == 1 && aa >= 1))) {
        return false;
      }
      return !(fw_compose(c) && ca < aa);
    case RuleType::BW_APPLY:
      return !bw_compose(c);
    case RuleType::BW_COMPOSE:
    case RuleType::BW_XCOMPOSE:
    case RuleType::BW_2_COMPOSE:
    case RuleType::BW_3_COMPOSE:
      // The reference tests the right child in both places.
      if (bw_compose(c) && (aa == 1 || (ca == 1 && aa >= 1))) {
        return false;
      }
      return !(bw_compose(c) && ba < aa);
    default:
      return true;
  }
}

bool eisner_original(RuleType a, RuleType b, RuleType c) noexcept {
  if (b == RuleType::LEX || c == RuleType::LEX) {
    return false;
  }
  switch (a) {
    case RuleType::FW_APPLY:
    case RuleType::FW_COMPOSE:
    case RuleType::FW_XCOMPOSE:
    case RuleType::FW_2_COMPOSE:
    case RuleType::FW_3_COMPOSE:
      return !fw_compose(b);
    case RuleType::BW_APPLY:
    case RuleType::BW_COMPOSE:
    case RuleType::BW_XCOMPOSE:
    case RuleType::BW_2_COMPOSE:
    case RuleType::BW_3_COMPOSE:
      return !bw_compose(c);
    default:
      return true;
  }
}

// Eisner's constraints plus those on type-raising and coordination.
bool full_without_punctuation(RuleType a, int aa, RuleType b, int ba, RuleType c, int ca) noexcept {
  if (b == RuleType::LEX || c == RuleType::LEX) {
    return false;
  }
  switch (a) {
    case RuleType::FW_APPLY:
      // Constraint 5: the output of type-raising cannot be the functor in application.
      return !fw_compose(b) && b != RuleType::FW_TYPERAISE;
    case RuleType::FW_COMPOSE:
    case RuleType::FW_XCOMPOSE:
    case RuleType::FW_2_COMPOSE:
    case RuleType::FW_3_COMPOSE:
      if (fw_compose(b) && (aa == 1 || (ba == 1 && aa >= 1))) {
        return false;
      }
      if (fw_compose(c) && ca < aa) {
        return false;
      }
      // Constraint 4: the output of >T cannot be primary input to >Bn if the
      // secondary input is the output of <Bm, m>n.
      return !(b == RuleType::FW_TYPERAISE && bw_compose(c) && ca > aa);
    case RuleType::BW_APPLY:
      return !bw_compose(c) && c != RuleType::BW_TYPERAISE;
    case RuleType::BW_COMPOSE:
    case RuleType::BW_XCOMPOSE:
    case RuleType::BW_2_COMPOSE:
    case RuleType::BW_3_COMPOSE:
      if (bw_compose(c) && (aa == 1 || (ca == 1 && aa >= 1))) {
        return false;
      }
      if (bw_compose(c) && ba < aa) {
        return false;
      }
      return !(c == RuleType::BW_TYPERAISE && fw_compose(b) && ba > aa);
    case RuleType::BW_CONJOIN:
      // Not in the paper: X X[conj] X[conj] would be ambiguous.
      return b != RuleType::BW_CONJOIN;
    default:
      return true;
  }
}

bool full(RuleType a, int aa, RuleType b, int ba, RuleType c, int ca) noexcept {
  if (b == RuleType::LEX || c == RuleType::LEX) {
    return false;
  }
  if (a == RuleType::FW_PUNCT || a == RuleType::BW_PUNCT) {
    // Punctuation attaches to constituents, not to type-raised categories.
    if (b == RuleType::FW_TYPERAISE || c == RuleType::BW_TYPERAISE) {
      return false;
    }
    if (a == RuleType::BW_PUNCT && b == RuleType::FW_PUNCT) {
      return false;
    }
  }
  return full_without_punctuation(a, aa, b, ba, c, ca);
}

constexpr bool restricted_action(Action action) noexcept {
  return action == Action::B1ModTR || action == Action::B2ModTR || action == Action::B3Mod_B2TR_B0Else;
}

}  // namespace

bool unary_normal_form(NormalForm form, RuleType previous, RuleType current) noexcept {
  switch (form) {
    case NormalForm::None:
    case NormalForm::Eisner:
    case NormalForm::Eisner_Orig:
      return true;
    case NormalForm::Full_noPunct:
    case NormalForm::Full:
      // Constraint 6: the result of coordination cannot be type-raised.
      return !((previous == RuleType::FW_CONJOIN || previous == RuleType::BW_CONJOIN) && is_type_raising(current));
  }
  return false;
}

bool binary_normal_form(NormalForm form, RuleType parent, int parent_arity, RuleType left, int left_arity,
                        RuleType right, int right_arity) noexcept {
  switch (form) {
    case NormalForm::Eisner:
      return eisner(parent, parent_arity, left, left_arity, right, right_arity);
    case NormalForm::Eisner_Orig:
      return eisner_original(parent, left, right);
    case NormalForm::Full_noPunct:
      return full_without_punctuation(parent, parent_arity, left, left_arity, right, right_arity);
    case NormalForm::Full:
      return full(parent, parent_arity, left, left_arity, right, right_arity);
    case NormalForm::None:
      return true;
  }
  return false;
}

bool within_parsing_power(Action action, RuleType left_history, bool left_modifier, RuleType right_history,
                          bool right_modifier, RuleType rule) noexcept {
  switch (rule) {
    case RuleType::FW_APPLY:
      return !is_type_raising(left_history);
    case RuleType::BW_APPLY:
      return !is_type_raising(right_history);
    case RuleType::FW_COMPOSE:
    case RuleType::FW_XCOMPOSE:
    case RuleType::FW_2_COMPOSE:
    case RuleType::FW_3_COMPOSE:
    case RuleType::FW_4_COMPOSE:
      // The primary functor must be a modifier or type-raised, the secondary must not be a modifier.
      return !restricted_action(action) || ((left_modifier || is_type_raising(left_history)) && !right_modifier);
    case RuleType::BW_COMPOSE:
    case RuleType::BW_XCOMPOSE:
    case RuleType::BW_2_COMPOSE:
    case RuleType::BW_3_COMPOSE:
    case RuleType::BW_4_COMPOSE:
      return !restricted_action(action) || ((right_modifier || is_type_raising(right_history)) && !left_modifier);
    default:
      return true;
  }
}

}  // namespace ccgi::grammar
