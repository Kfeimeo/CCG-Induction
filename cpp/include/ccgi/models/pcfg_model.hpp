#pragma once

// Two simple models over the same forests: a PCFG over category expansions
// (CCGInduction.models.PCFGModel) and the head and sister model of the
// AAAI 2012 system (CCGInduction.models.AAAI12Model).
//
// The reference versions of both fail as soon as they are used: the PCFG
// reads the right child of unary rules; the other never initialises its
// emission distribution and builds the contexts of head and sister by the
// head of the rule but scores them by the type of the step. These are the
// models they were meant to be.

#include <map>
#include <utility>

#include "ccgi/models/model.hpp"

namespace ccgi::models {

/// P(children | parent).
class PCFGModel final : public Model {
 public:
  explicit PCFGModel(grammar::Grammar& grammar);

  learning::Distribution p_expansion;

  [[nodiscard]] std::string_view kind() const noexcept override { return "PCFGModel"; }
  void build_unary_context(parser::Chart& chart, parser::ChartItem& parent, parser::BackPointer& bp) override;
  void build_binary_context(parser::Chart& chart, parser::ChartItem& parent, parser::BackPointer& bp) override;
  [[nodiscard]] double prob(const parser::Chart& chart, const parser::ChartItem& parent,
                            const parser::BackPointer& bp) const override;
  void count(const parser::Chart& chart, const parser::ChartItem& parent, const parser::BackPointer& bp,
             double value, learning::CountsArray& counts) override;

 private:
  void add(parser::ChartItem& parent, parser::BackPointer& bp, double v);

  /// Outcome ids of the pairs of children seen; -1 is the right child of a unary rule.
  std::map<std::pair<std::int64_t, std::int64_t>, std::int64_t> children_;
};

/// A category rewrites as lexical, unary, left- or right-headed; then come
/// the word, or the head category and, given that, its sister.
class AAAI12Model final : public Model {
 public:
  explicit AAAI12Model(grammar::Grammar& grammar);

  learning::Distribution p_expansion;  // type | parent
  learning::Distribution p_emission;   // word | parent, type
  learning::Distribution p_head;       // head | parent, type
  learning::Distribution p_sister;     // sister | parent, type, head

  [[nodiscard]] std::string_view kind() const noexcept override { return "AAAI12Model"; }
  void build_unary_context(parser::Chart& chart, parser::ChartItem& parent, parser::BackPointer& bp) override;
  void build_binary_context(parser::Chart& chart, parser::ChartItem& parent, parser::BackPointer& bp) override;
  [[nodiscard]] double prob(const parser::Chart& chart, const parser::ChartItem& parent,
                            const parser::BackPointer& bp) const override;
  void count(const parser::Chart& chart, const parser::ChartItem& parent, const parser::BackPointer& bp,
             double value, learning::CountsArray& counts) override;

 private:
  void add(learning::Distribution& distribution, const learning::Pair& context, std::int64_t outcome, double v);

  std::int64_t lex_ = 0;
  std::int64_t unary_ = 0;
  std::int64_t left_ = 0;
  std::int64_t right_ = 0;
};

}  // namespace ccgi::models
