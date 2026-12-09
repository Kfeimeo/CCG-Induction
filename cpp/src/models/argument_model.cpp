#include "ccgi/models/argument_model.hpp"

#include <cmath>

#include "ccgi/math/log.hpp"

namespace ccgi::models {

namespace lg = math::log;
using grammar::RuleDirection;
using grammar::RuleType;
using learning::CountsArray;
using learning::Pair;
using parser::BackPointer;
using parser::Chart;
using parser::ChartItem;

namespace {

std::int64_t tag_at(const Chart& chart, int position) { return chart.tags().at(static_cast<std::size_t>(position)); }
std::int64_t word_at(const Chart& chart, int position) { return chart.words().at(static_cast<std::size_t>(position)); }

}  // namespace

ArgumentModel::ArgumentModel(grammar::Grammar& grammar)
    : Model(grammar),
      p_comb(*this, "p_Comb", grammar.configuration()),
      p_tag(*this, "p_Tag", grammar.configuration()),
      p_arg(*this, "p_Arg", grammar.configuration()),
      p_type(*this, "p_Type", grammar.configuration()),
      p_word(*this, "p_Word", grammar.configuration()),
      p_has_punct(*this, "p_HasPunct", grammar.configuration()),
      p_punct(*this, "p_Punct", grammar.configuration()) {
  distributions_ = {&p_comb, &p_tag, &p_arg, &p_type, &p_word, &p_has_punct, &p_punct};
  for (int i = 0; i < grammar::kRuleTypeCount; ++i) {
    const auto type = static_cast<RuleType>(i);
    rule_type_[type] = grammar.lex(grammar::to_string(type));
  }
  lex = grammar.lex("#LEX#");
  left = grammar.lex("#LEFT#");
  right = grammar.lex("#RIGHT#");
  unary = grammar.lex("#UNARY#");
  true_id = grammar.lex("#TRUE#");
  false_id = grammar.lex("#FALSE#");
  none_ = grammar.lex("#NONE#");
  fw_ = grammar.lex("#FW#");
  bw_ = grammar.lex("#BW#");
  left_array_ = Pair{left};
  right_array_ = Pair{right};
}

std::int64_t ArgumentModel::punc(parser::Punctuation punctuation) const noexcept {
  switch (punctuation) {
    case parser::Punctuation::FW:
      return fw_;
    case parser::Punctuation::BW:
      return bw_;
    default:
      return none_;
  }
}

bool ArgumentModel::punctuation_token(const Chart& chart, int position) const {
  return grammar().tagset().is_punctuation(chart.sentence().tag(position));
}

void ArgumentModel::init() {
  p_comb.init();
  p_tag.init();
  p_arg.init();
  p_type.init();
  p_word.init();
  if (!configuration().ignore_punctuation) {
    p_has_punct.init();
    p_punct.init();
  }
  initialized = true;
}

void ArgumentModel::save_state(io::ArchiveWriter& out) const {
  Model::save_state(out);
  out.boolean(lexicalized);
  out.boolean(lexical_transition);
}

void ArgumentModel::load_state(io::ArchiveReader& in) {
  Model::load_state(in);
  lexicalized = in.boolean();
  lexical_transition = in.boolean();
}

void ArgumentModel::update() {
  p_comb.update();
  p_tag.update();
  p_arg.update();
  p_type.update();
  p_word.update();
  if (!configuration().ignore_punctuation) {
    p_has_punct.update();
    p_punct.update();
  }
}

std::string ArgumentModel::word(std::int64_t id) const {
  return grammar().words().contains(id) ? grammar().words().word(id) : "null";
}

std::string ArgumentModel::pretty_cond(const Pair& context, const learning::Distribution& d) const {
  const auto cat = [&](int i) { return grammar().pretty(context.variable(i)); };
  const auto name = [&](int i) { return word(context.variable(i)); };
  if (&d == &p_comb) {
    return "P:" + cat(0) + " D:" + name(1) + " Y:" + cat(2);
  }
  if (&d == &p_tag || &d == &p_word || &d == &p_type) {
    return "P:" + cat(0);
  }
  if (&d == &p_arg) {
    return "P:" + cat(0) + " D:" + name(1);
  }
  if (&d == &p_punct) {
    return "D:" + name(0) + " H:" + name(1) + " P:" + cat(2);
  }
  if (&d == &p_has_punct) {
    return "D:" + name(0) + " H:" + name(1);
  }
  return "null";
}

std::string ArgumentModel::pretty_outcome(std::int64_t outcome, const learning::Distribution& d) const {
  if (&d == &p_comb) {
    return "T:" + word(outcome);
  }
  if (&d == &p_tag) {
    return "t:" + grammar().pretty(outcome);
  }
  if (&d == &p_word) {
    return "w:" + grammar().pretty(outcome);
  }
  if (&d == &p_arg) {
    return "Y:" + grammar().pretty(outcome);
  }
  if (&d == &p_type) {
    return "D:" + word(outcome);
  }
  if (&d == &p_punct) {
    return "m:" + grammar().pretty(outcome);
  }
  if (&d == &p_has_punct) {
    return "B:" + word(outcome);
  }
  return "null";
}

// ---------------------------------------------------------------- contexts

void ArgumentModel::build_unary_context(Chart& chart, ChartItem& parent, BackPointer& bp) {
  Model::build_unary_context(chart, parent, bp);
  bp.combinator = rule_type_.at(bp.rule.type);
  double v = lg::kZero;
  if (bp.rule.type == RuleType::PRODUCTION) {
    bp.type = lex;
    if (!test_) {
      v = lg::div(std::log(parent.outside_parses), std::log(chart.parses));
    }
    add_emit(chart, parent, bp, v);
  } else {
    bp.type = unary;
    bp.y = y_cats_.try_emplace(bp.rule, bp.rule.b).first->second;
    if (!test_) {
      v = lg::div(std::log(parent.outside_parses * bp.left->parses), std::log(chart.parses));
    }
    add_y(chart, parent, bp, v);
    add_comb(chart, parent, bp, v);
    if (parent.category == chart.top->category) {
      add_top(chart, parent, *bp.left, v);
    }
  }
  add_type(chart, parent, bp, v);
}

void ArgumentModel::build_binary_context(Chart& chart, ChartItem& parent, BackPointer& bp) {
  Model::build_binary_context(chart, parent, bp);
  const grammar::Rule& rule = bp.rule;
  auto known = y_cats_.find(rule);
  if (known == y_cats_.end()) {
    const ccg::Category& l = grammar().category(rule.b);
    const ccg::Category& r = grammar().category(rule.c);
    std::int64_t y = 0;
    switch (rule.type) {
      case RuleType::FW_APPLY:
      case RuleType::FW_COMPOSE:
      case RuleType::FW_2_COMPOSE:
      case RuleType::FW_3_COMPOSE:
      case RuleType::FW_4_COMPOSE:
      case RuleType::FW_XCOMPOSE:
        y = l.argument().id();
        break;
      case RuleType::BW_APPLY:
      case RuleType::BW_COMPOSE:
      case RuleType::BW_2_COMPOSE:
      case RuleType::BW_3_COMPOSE:
      case RuleType::BW_4_COMPOSE:
      case RuleType::BW_XCOMPOSE:
        y = r.argument().id();
        break;
      case RuleType::FW_CONJOIN:
      case RuleType::FW_PUNCT:
      case RuleType::BW_TYPECHANGE:
        y = rule.b;
        break;
      case RuleType::BW_CONJOIN:
        y = grammar().nt(ccg::Category(grammar().atoms().intern("[conj]")));
        break;
      case RuleType::BW_PUNCT:
      case RuleType::FW_TYPECHANGE:
        y = rule.c;
        break;
      case RuleType::FW_SUBSTITUTION:
        y = r.result().argument().id();
        break;
      default:
        throw ModelError("Not fully implemented: " + grammar().rule_to_string(rule));
    }
    known = y_cats_.emplace(rule, y).first;
  }
  if ((rule.head == RuleDirection::Left && !grammar::is_type_raising(bp.left->type)) ||
      (rule.head == RuleDirection::Right && grammar::is_type_raising(bp.right->type))) {
    bp.type = left;
  } else {
    bp.type = right;
  }
  bp.combinator = rule_type_.at(rule.type);
  bp.y = known->second;
  double v = lg::kZero;
  if (!test_) {
    v = lg::div(std::log(parent.outside_parses * bp.left->parses * bp.right->parses), std::log(chart.parses));
  }
  add_type(chart, parent, bp, v);
  add_comb(chart, parent, bp, v);
  add_y(chart, parent, bp, v);
}

Pair ArgumentModel::has_punct_cond(const BackPointer& bp) const {
  if (bp.rule.type == RuleType::FW_PUNCT) {
    return {left, punc(bp.right->punc)};
  }
  return {right, punc(bp.left->punc)};
}

Pair ArgumentModel::emit_punct_cond(const ChartItem& parent, const BackPointer& bp) const {
  if (bp.type == right) {
    return {left, punc(bp.right->punc), parent.category};
  }
  return {right, punc(bp.left->punc), parent.category};
}

void ArgumentModel::add_top(Chart& /*chart*/, ChartItem& /*parent*/, ChartItem& child, double v) {
  if (!test_ && !configuration().ignore_punctuation) {
    p_has_punct.add_context({left, punc(child.punc)}, false_id);
    p_has_punct.add_context({right, punc(child.punc)}, false_id);
    if (prior()) {
      prior_counts.add(p_has_punct, {right, punc(child.punc)}, false_id, v);
      prior_counts.add(p_has_punct, {left, punc(child.punc)}, false_id, v);
    }
  }
}

void ArgumentModel::add_type(Chart& /*chart*/, ChartItem& parent, BackPointer& bp, double v) {
  if (punctuation_rule(bp) || test_) {
    return;
  }
  p_type.add_context(type_cond(parent), bp.type);
  if (prior()) {
    prior_counts.add(p_type, type_cond(parent), bp.type, v);
  }
}

void ArgumentModel::add_comb(Chart& /*chart*/, ChartItem& parent, BackPointer& bp, double v) {
  if (punctuation_rule(bp) || test_) {
    return;
  }
  p_comb.add_context(comb_cond(parent, bp), bp.combinator);
  if (prior()) {
    prior_counts.add(p_comb, comb_cond(parent, bp), bp.combinator, v);
  }
}

void ArgumentModel::add_emit(Chart& chart, ChartItem& parent, BackPointer& bp, double v) {
  // Punctuation is generated where it attaches.
  if (!configuration().ignore_punctuation && punctuation_token(chart, bp.left->x)) {
    return;
  }
  if (!test_) {
    const std::int64_t tag = tag_at(chart, parent.x);
    const std::int64_t word = word_at(chart, parent.x);
    p_tag.add_context(emit_cond(parent), tag);
    p_word.add_context(emit_word_cond(parent), word);
    if (prior()) {
      prior_counts.add(p_tag, emit_cond(parent), tag, v);
      prior_counts.add(p_word, emit_word_cond(parent), word, v);
    }
  }
}

void ArgumentModel::add_y(Chart& chart, ChartItem& parent, BackPointer& bp, double v) {
  if (test_) {
    return;
  }
  if (!punctuation_rule(bp)) {
    p_arg.add_context(arg_cond(parent, bp), bp.y);
    if (prior()) {
      prior_counts.add(p_arg, arg_cond(parent, bp), bp.y, v);
    }
  }
  add_punct_y(chart, parent, bp, v);
}

void ArgumentModel::add_punct_y(Chart& chart, ChartItem& parent, BackPointer& bp, double v) {
  if (test_) {
    return;
  }
  if (punctuation_rule(bp)) {
    p_has_punct.add_context(has_punct_cond(bp), true_id);
    if (prior()) {
      prior_counts.add(p_has_punct, has_punct_cond(bp), true_id, v);
    }
    const ChartItem& mark = bp.rule.type == RuleType::FW_PUNCT ? *bp.left : *bp.right;
    const std::int64_t tag = tag_at(chart, mark.x);
    p_punct.add_context(emit_punct_cond(parent, bp), tag);
    if (prior()) {
      prior_counts.add(p_punct, emit_punct_cond(parent, bp), tag, v);
    }
  } else if (!configuration().ignore_punctuation && !bp.is_unary()) {
    // The head is complete: nothing more attaches to the other child.
    const ChartItem* other = bp.type == right ? bp.left : bp.type == left ? bp.right : nullptr;
    if (other != nullptr) {
      p_has_punct.add_context({left, punc(other->punc)}, false_id);
      p_has_punct.add_context({right, punc(other->punc)}, false_id);
      if (prior()) {
        prior_counts.add(p_has_punct, {left, punc(other->punc)}, false_id, v);
        prior_counts.add(p_has_punct, {right, punc(other->punc)}, false_id, v);
      }
    }
  }
}

// ---------------------------------------------------------------- probabilities

double ArgumentModel::bracket_probability(const Chart& chart, const ChartItem& item) const {
  if (!configuration().soft_bracket_constraints) {
    return lg::kOne;
  }
  return chart.crossing_brackets(item.x, item.y) ? configuration().soft_bracket_weighting_penalty_log()
                                                 : configuration().soft_bracket_weighting_log();
}

double ArgumentModel::entity_probability(const Chart& chart, const ChartItem& item) const {
  if (!configuration().soft_entity_n_constraints || !chart.full_entity(item.x, item.y)) {
    return lg::kOne;
  }
  return ccg::is_n(grammar().category(item.category)) ? configuration().soft_bracket_weighting_log()
                                                      : configuration().soft_bracket_weighting_penalty_log();
}

double ArgumentModel::prob(const Chart& chart, const ChartItem& parent, const BackPointer& bp) const {
  const bool punctuated = !configuration().ignore_punctuation;
  if (punctuated && punctuation_rule(bp)) {
    return punctuation(chart, parent, bp);
  }
  if (bp.type == lex && punctuation_token(chart, parent.x)) {
    return lg::kOne;  // generated where it attaches
  }
  double value;
  if (bp.type == lex) {
    if (!lexicalized || lexical_transition) {
      value = lg::mul(p_type.p(type_cond(parent), bp.type), p_tag.p(emit_cond(parent), tag_at(chart, parent.x)));
    } else {
      value =
          lg::mul(p_type.p(type_cond(parent), bp.type), p_word.p(emit_word_cond(parent), word_at(chart, parent.x)));
    }
  } else {
    const double factors[] = {p_type.p(type_cond(parent), bp.type), p_comb.p(comb_cond(parent, bp), bp.combinator),
                              p_arg.p(arg_cond(parent, bp), bp.y), bracket_probability(chart, parent),
                              entity_probability(chart, parent)};
    value = lg::mul(factors);
  }
  return punctuated ? punctuation(value, bp) : value;
}

// Nothing attaches to the non-head child of a binary step, nor to the sentence.
double ArgumentModel::punctuation(double value, const BackPointer& bp) const {
  if (bp.is_unary() && bp.rule.type != RuleType::TYPE_TOP) {
    return value;
  }
  const ChartItem& complete = (!bp.is_unary() && bp.rule.head == RuleDirection::Left) ? *bp.right : *bp.left;
  return lg::mul(value, p_has_punct.p({left, punc(complete.punc)}, false_id),
                 p_has_punct.p({right, punc(complete.punc)}, false_id));
}

double ArgumentModel::punctuation(const Chart& chart, const ChartItem& parent, const BackPointer& bp) const {
  const ChartItem& mark = bp.rule.type == RuleType::FW_PUNCT ? *bp.left : *bp.right;
  return lg::mul(p_has_punct.p(has_punct_cond(bp), true_id),
                 p_punct.p(emit_punct_cond(parent, bp), tag_at(chart, mark.x)));
}

// The steps of prob(), in the same order.
ArgumentModel::Factors ArgumentModel::factors(const Chart& chart, const ChartItem& parent,
                                              const BackPointer& bp) const {
  Factors result;
  const bool punctuated = !configuration().ignore_punctuation;
  if (punctuated && punctuation_rule(bp)) {
    const ChartItem& mark = bp.rule.type == RuleType::FW_PUNCT ? *bp.left : *bp.right;
    result.add(p_has_punct, has_punct_cond(bp), true_id);
    result.add(p_punct, emit_punct_cond(parent, bp), tag_at(chart, mark.x));
    return result;
  }
  if (bp.type == lex) {
    if (punctuation_token(chart, parent.x)) {
      return result;
    }
    result.add(p_type, type_cond(parent), bp.type);
    if (!lexicalized || lexical_transition) {
      result.add(p_tag, emit_cond(parent), tag_at(chart, parent.x));
    } else {
      result.add(p_word, emit_word_cond(parent), word_at(chart, parent.x));
    }
    return result;
  }
  result.add(p_type, type_cond(parent), bp.type);
  result.add(p_comb, comb_cond(parent, bp), bp.combinator);
  result.add(p_arg, arg_cond(parent, bp), bp.y);
  result.fixed = lg::mul(bracket_probability(chart, parent), entity_probability(chart, parent));
  if (punctuated && (!bp.is_unary() || bp.rule.type == RuleType::TYPE_TOP)) {
    const ChartItem& complete = (!bp.is_unary() && bp.rule.head == RuleDirection::Left) ? *bp.right : *bp.left;
    result.add(p_has_punct, {left, punc(complete.punc)}, false_id);
    result.add(p_has_punct, {right, punc(complete.punc)}, false_id);
  }
  return result;
}

// ---------------------------------------------------------------- counts

void ArgumentModel::punctuation_count(CountsArray& counts, double value, const Chart& chart, const ChartItem& parent,
                                      const BackPointer& bp) {
  if (punctuation_rule(bp)) {
    const ChartItem& mark = bp.rule.type == RuleType::FW_PUNCT ? *bp.left : *bp.right;
    counts.add(p_has_punct, has_punct_cond(bp), true_id, value);
    counts.add(p_punct, emit_punct_cond(parent, bp), tag_at(chart, mark.x), value);
    return;
  }
  const ChartItem* complete = nullptr;
  if (!bp.is_unary()) {
    if (bp.rule.head == RuleDirection::Left) {
      complete = bp.right;
    } else if (bp.rule.head == RuleDirection::Right) {
      complete = bp.left;
    }
  } else if (bp.rule.type == RuleType::TYPE_TOP) {
    complete = bp.left;
  }
  if (complete != nullptr) {
    counts.add(p_has_punct, {left, punc(complete->punc)}, false_id, value);
    counts.add(p_has_punct, {right, punc(complete->punc)}, false_id, value);
  }
}

void ArgumentModel::count(const Chart& chart, const ChartItem& parent, const BackPointer& bp, double value,
                          CountsArray& counts) {
  const bool punctuated = !configuration().ignore_punctuation;
  if (punctuated && punctuation_rule(bp)) {
    punctuation_count(counts, value, chart, parent, bp);
    return;
  }
  if (lexical_transition) {
    counts.add(p_word, emit_word_cond(parent), word_at(chart, parent.x), value);
  } else {
    counts.add(p_type, type_cond(parent), bp.type, value);
    if (bp.type == lex) {
      counts.add(p_tag, emit_cond(parent), tag_at(chart, parent.x), value);
      if (lexicalized) {
        counts.add(p_word, emit_word_cond(parent), word_at(chart, parent.x), value);
      }
    } else {
      counts.add(p_arg, arg_cond(parent, bp), bp.y, value);
      counts.add(p_comb, comb_cond(parent, bp), bp.combinator, value);
    }
  }
  if (punctuated) {
    punctuation_count(counts, value, chart, parent, bp);
  }
}

}  // namespace ccgi::models
