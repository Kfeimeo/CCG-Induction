#pragma once

// The argument model: a category rewrites as lexical, unary, left- or
// right-headed, then picks a combinator and the category of its argument
// (CCGInduction.models.ArgumentModel, ArgumentBackPointer). Punctuation is
// generated where it attaches to a complete constituent.

#include <array>
#include <map>
#include <utility>

#include "ccgi/models/model.hpp"

namespace ccgi::models {

class ArgumentModel : public Model {
 public:
  explicit ArgumentModel(grammar::Grammar& grammar);

  // ---- distributions
  learning::PYDistribution p_comb;       // combinator | parent, type, argument
  learning::PYDistribution p_tag;        // tag | category
  learning::PYDistribution p_arg;        // argument | parent, type
  learning::PYDistribution p_type;       // type | parent
  learning::PYDistribution p_word;       // word | category
  learning::PYDistribution p_has_punct;  // punctuation attaches? | side, punctuation absorbed so far
  learning::PYDistribution p_punct;      // punctuation tag | side, punctuation absorbed so far, parent

  /// Words are generated instead of tags.
  bool lexicalized = false;
  /// The first pass after lexicalize(): parse with tags, count words.
  bool lexical_transition = false;
  void lexicalize() noexcept { lexicalized = lexical_transition = true; }
  void delexicalize() noexcept { lexicalized = lexical_transition = false; }

  // ---- ids of the model's symbols
  std::int64_t lex = 0;
  std::int64_t unary = 0;
  std::int64_t left = 0;
  std::int64_t right = 0;
  std::int64_t true_id = 0;
  std::int64_t false_id = 0;
  [[nodiscard]] std::int64_t punc(parser::Punctuation punctuation) const noexcept;

  void build_unary_context(parser::Chart& chart, parser::ChartItem& parent, parser::BackPointer& bp) override;
  void build_binary_context(parser::Chart& chart, parser::ChartItem& parent, parser::BackPointer& bp) override;
  [[nodiscard]] double prob(const parser::Chart& chart, const parser::ChartItem& parent,
                            const parser::BackPointer& bp) const override;
  void count(const parser::Chart& chart, const parser::ChartItem& parent, const parser::BackPointer& bp,
             double value, learning::CountsArray& counts) override;
  void init() override;
  void update() override;
  [[nodiscard]] std::string_view kind() const noexcept override { return "ArgumentModel"; }
  void save_state(io::ArchiveWriter& out) const override;
  void load_state(io::ArchiveReader& in) override;
  [[nodiscard]] std::string pretty_cond(const learning::Pair& context,
                                        const learning::Distribution& distribution) const override;
  [[nodiscard]] std::string pretty_outcome(std::int64_t outcome,
                                           const learning::Distribution& distribution) const override;

  /// prob() taken apart: a weight that never changes and the probabilities
  /// it is multiplied with, each read from a distribution.
  struct Factors {
    double fixed = 0;
    int size = 0;
    std::array<std::pair<const learning::Distribution*, learning::Pair>, 5> terms;
    void add(const learning::Distribution& distribution, const learning::Pair& context, std::int64_t outcome) {
      terms.at(static_cast<std::size_t>(size++)) = {&distribution, learning::Pair(outcome, context)};
    }
  };
  [[nodiscard]] Factors factors(const parser::Chart& chart, const parser::ChartItem& parent,
                                const parser::BackPointer& bp) const;

  /// Weight of a span given the brackets and the named entities of the sentence.
  [[nodiscard]] double bracket_probability(const parser::Chart& chart, const parser::ChartItem& item) const;
  [[nodiscard]] double entity_probability(const parser::Chart& chart, const parser::ChartItem& item) const;

  // ---- contexts
  [[nodiscard]] static learning::Pair type_cond(const parser::ChartItem& parent) { return {parent.category}; }
  [[nodiscard]] static learning::Pair emit_cond(const parser::ChartItem& parent) { return {parent.category}; }
  [[nodiscard]] static learning::Pair emit_word_cond(const parser::ChartItem& parent) { return {parent.category}; }
  [[nodiscard]] static learning::Pair comb_cond(const parser::ChartItem& parent, const parser::BackPointer& bp) {
    return {parent.category, bp.type, bp.y};
  }
  [[nodiscard]] static learning::Pair arg_cond(const parser::ChartItem& parent, const parser::BackPointer& bp) {
    return {parent.category, bp.type};
  }
  [[nodiscard]] learning::Pair has_punct_cond(const parser::BackPointer& bp) const;
  [[nodiscard]] learning::Pair emit_punct_cond(const parser::ChartItem& parent, const parser::BackPointer& bp) const;

 protected:
  /// True when the counts of the forests initialise this distribution too
  /// (always for the base distributions of the hierarchical model).
  [[nodiscard]] bool prior() const noexcept { return configuration().uniform_prior; }
  [[nodiscard]] bool punctuation_rule(const parser::BackPointer& bp) const noexcept {
    return bp.rule.type == grammar::RuleType::FW_PUNCT || bp.rule.type == grammar::RuleType::BW_PUNCT;
  }
  /// The word behind an id, "null" when there is none (Grammar.Words.get).
  [[nodiscard]] std::string word(std::int64_t id) const;
  [[nodiscard]] bool punctuation_token(const parser::Chart& chart, int position) const;

  // What a step of a forest adds to the contexts (and prior counts).
  virtual void add_type(parser::Chart& chart, parser::ChartItem& parent, parser::BackPointer& bp, double v);
  virtual void add_comb(parser::Chart& chart, parser::ChartItem& parent, parser::BackPointer& bp, double v);
  virtual void add_emit(parser::Chart& chart, parser::ChartItem& parent, parser::BackPointer& bp, double v);
  virtual void add_y(parser::Chart& chart, parser::ChartItem& parent, parser::BackPointer& bp, double v);
  virtual void add_punct_y(parser::Chart& chart, parser::ChartItem& parent, parser::BackPointer& bp, double v);
  virtual void add_top(parser::Chart& chart, parser::ChartItem& parent, parser::ChartItem& child, double v);
  virtual void punctuation_count(learning::CountsArray& counts, double value, const parser::Chart& chart,
                                 const parser::ChartItem& parent, const parser::BackPointer& bp);

  learning::Pair left_array_;
  learning::Pair right_array_;

 private:
  [[nodiscard]] double punctuation(double value, const parser::BackPointer& bp) const;
  [[nodiscard]] double punctuation(const parser::Chart& chart, const parser::ChartItem& parent,
                                   const parser::BackPointer& bp) const;

  std::map<grammar::Rule, std::int64_t> y_cats_;
  std::map<grammar::RuleType, std::int64_t> rule_type_;
  std::int64_t none_ = 0;
  std::int64_t fw_ = 0;
  std::int64_t bw_ = 0;
};

}  // namespace ccgi::models
