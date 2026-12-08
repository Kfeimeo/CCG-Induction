#include "ccgi/models/pcfg_model.hpp"

#include <cmath>

#include "ccgi/math/log.hpp"

namespace ccgi::models {

namespace lg = math::log;
using grammar::RuleDirection;
using grammar::RuleType;
using learning::Pair;
using parser::BackPointer;
using parser::Chart;
using parser::ChartItem;

namespace {

// The share of the derivations of the sentence that use a step.
double share(const Chart& chart, const ChartItem& parent, const BackPointer& bp) {
  double parses = parent.outside_parses;
  if (bp.rule.type != RuleType::PRODUCTION) {
    parses *= bp.left->parses;
  }
  if (!bp.is_unary()) {
    parses *= bp.right->parses;
  }
  return lg::div(std::log(parses), std::log(chart.parses));
}

std::int64_t word_at(const Chart& chart, int position) { return chart.words().at(static_cast<std::size_t>(position)); }

}  // namespace

// ---------------------------------------------------------------- PCFGModel

PCFGModel::PCFGModel(grammar::Grammar& grammar) : Model(grammar), p_expansion(*this, "p_Expansion", grammar.configuration()) {
  distributions_ = {&p_expansion};
}

void PCFGModel::add(ChartItem& parent, BackPointer& bp, double v) {
  const std::pair<std::int64_t, std::int64_t> children{bp.left->category, bp.is_unary() ? -1 : bp.right->category};
  const auto next = static_cast<std::int64_t>(children_.size());
  bp.y = children_.try_emplace(children, next).first->second;
  if (test_) {
    return;
  }
  p_expansion.add_context({parent.category}, bp.y);
  if (configuration().uniform_prior) {
    p_expansion.prior_counts(Pair(bp.y, {parent.category}), v);
  }
}

void PCFGModel::build_unary_context(Chart& chart, ChartItem& parent, BackPointer& bp) {
  Model::build_unary_context(chart, parent, bp);
  add(parent, bp, share(chart, parent, bp));
}

void PCFGModel::build_binary_context(Chart& chart, ChartItem& parent, BackPointer& bp) {
  Model::build_binary_context(chart, parent, bp);
  add(parent, bp, share(chart, parent, bp));
}

double PCFGModel::prob(const Chart& /*chart*/, const ChartItem& parent, const BackPointer& bp) const {
  return p_expansion.p({parent.category}, bp.y);
}

void PCFGModel::count(const Chart& /*chart*/, const ChartItem& parent, const BackPointer& bp, double value,
                      learning::CountsArray& counts) {
  counts.add(p_expansion, {parent.category}, bp.y, value);
}

// ---------------------------------------------------------------- AAAI12Model

AAAI12Model::AAAI12Model(grammar::Grammar& grammar)
    : Model(grammar),
      p_expansion(*this, "p_Expansion", grammar.configuration()),
      p_emission(*this, "p_Emission", grammar.configuration()),
      p_head(*this, "p_Head", grammar.configuration()),
      p_sister(*this, "p_Sister", grammar.configuration()) {
  distributions_ = {&p_sister, &p_head, &p_emission, &p_expansion};
  lex_ = grammar.lex("#LEX#");
  left_ = grammar.lex("#LEFT#");
  right_ = grammar.lex("#RIGHT#");
  unary_ = grammar.lex("#UNARY#");
}

void AAAI12Model::add(learning::Distribution& distribution, const Pair& context, std::int64_t outcome, double v) {
  if (test_) {
    return;
  }
  distribution.add_context(context, outcome);
  if (configuration().uniform_prior) {
    distribution.prior_counts(Pair(outcome, context), v);
  }
}

void AAAI12Model::build_unary_context(Chart& chart, ChartItem& parent, BackPointer& bp) {
  Model::build_unary_context(chart, parent, bp);
  const double v = share(chart, parent, bp);
  if (bp.rule.type == RuleType::PRODUCTION) {
    bp.type = lex_;
    add(p_expansion, {parent.category}, bp.type, v);
    add(p_emission, {parent.category, bp.type}, word_at(chart, parent.x), v);
  } else {
    bp.type = unary_;
    add(p_expansion, {parent.category}, bp.type, v);
    add(p_head, {parent.category, bp.type}, bp.left->category, v);
  }
}

void AAAI12Model::build_binary_context(Chart& chart, ChartItem& parent, BackPointer& bp) {
  Model::build_binary_context(chart, parent, bp);
  const grammar::Rule& rule = bp.rule;
  if ((rule.head == RuleDirection::Left && !grammar::is_type_raising(bp.left->type)) ||
      (rule.head == RuleDirection::Right && grammar::is_type_raising(bp.right->type))) {
    bp.type = left_;
  } else {
    bp.type = right_;
  }
  const double v = share(chart, parent, bp);
  add(p_expansion, {parent.category}, bp.type, v);
  // Head and sister as they are scored: by the type, which differs from the
  // head of the rule under type raising.
  const ChartItem& head = bp.type == left_ ? *bp.left : *bp.right;
  const ChartItem& sister = bp.type == left_ ? *bp.right : *bp.left;
  add(p_head, {parent.category, bp.type}, head.category, v);
  add(p_sister, {parent.category, bp.type, head.category}, sister.category, v);
}

double AAAI12Model::prob(const Chart& chart, const ChartItem& parent, const BackPointer& bp) const {
  const double expansion = p_expansion.p({parent.category}, bp.type);
  if (bp.type == lex_) {
    return lg::mul(expansion, p_emission.p({parent.category, bp.type}, word_at(chart, parent.x)));
  }
  if (bp.type == unary_) {
    return lg::mul(expansion, p_head.p({parent.category, bp.type}, bp.left->category));
  }
  const ChartItem& head = bp.type == left_ ? *bp.left : *bp.right;
  const ChartItem& sister = bp.type == left_ ? *bp.right : *bp.left;
  return lg::mul(expansion, p_head.p({parent.category, bp.type}, head.category),
                 p_sister.p({parent.category, bp.type, head.category}, sister.category));
}

void AAAI12Model::count(const Chart& chart, const ChartItem& parent, const BackPointer& bp, double value,
                        learning::CountsArray& counts) {
  counts.add(p_expansion, {parent.category}, bp.type, value);
  if (bp.type == lex_) {
    counts.add(p_emission, {parent.category, bp.type}, word_at(chart, parent.x), value);
  } else if (bp.type == unary_) {
    counts.add(p_head, {parent.category, bp.type}, bp.left->category, value);
  } else {
    const ChartItem& head = bp.type == left_ ? *bp.left : *bp.right;
    const ChartItem& sister = bp.type == left_ ? *bp.right : *bp.left;
    counts.add(p_head, {parent.category, bp.type}, head.category, value);
    counts.add(p_sister, {parent.category, bp.type, head.category}, sister.category, value);
  }
}

}  // namespace ccgi::models
