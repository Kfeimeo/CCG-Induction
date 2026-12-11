#pragma once

// The argument model with hierarchical Dirichlet process priors: arguments,
// tags, words and punctuation back off to distributions shared by all
// categories (CCGInduction.models.HDPArgumentModel).

#include "ccgi/models/argument_model.hpp"

namespace ccgi::models {

class HDPArgumentModel final : public ArgumentModel {
 public:
  /// The configuration gives four concentration parameters (alphaPower):
  /// arguments, tags, words, punctuation.
  explicit HDPArgumentModel(grammar::Grammar& grammar);

  learning::PYDistribution base_args;
  learning::PYDistribution base_tags;
  learning::PYDistribution base_words;
  learning::PYDistribution base_punct;           // punctuation tag | side
  learning::PYDistribution p_punct_prev;         // punctuation tag | side, punctuation absorbed so far
  learning::PYDistribution base_has_punct;
  learning::PYDistribution p_has_punct_no_hist;  // punctuation attaches? | side

  void init() override;
  void update() override;
  void new_sticks();
  /// PruneLexicon: forbids lexical categories with p(category | tag) under
  /// configuration.cond_prob_threshold, punctuation and conjunctions
  /// aside. With printModelsVerbose the probabilities go to LexiconN.txt.gz,
  /// a file LoadLexicon reads.
  void disallow_low_cond_prob_cats();
  /// RemapTags (grammar.TagMapper): the expected count of every lexical
  /// category of a forest becomes a prior count of its emitting the new tag
  /// and word of its token, and the category a new lexical category of that
  /// tag. Per position of the chart: the new tag and word as symbols, and
  /// the new tag.
  void remap_emissions(parser::Chart& chart, const std::vector<std::int64_t>& new_tags,
                       const std::vector<std::int64_t>& new_words, const std::vector<data::Pos>& clusters);
  [[nodiscard]] std::string_view kind() const noexcept override { return "HDPArgumentModel"; }
  [[nodiscard]] learning::Pair backoff(const learning::Pair& context,
                                       const learning::Distribution& distribution) const override;
  [[nodiscard]] std::string pretty_cond(const learning::Pair& context,
                                        const learning::Distribution& distribution) const override;
  [[nodiscard]] std::string pretty_outcome(std::int64_t outcome,
                                           const learning::Distribution& distribution) const override;
  void count(const parser::Chart& chart, const parser::ChartItem& parent, const parser::BackPointer& bp,
             double value, learning::CountsArray& counts) override;

 protected:
  void add_emit(parser::Chart& chart, parser::ChartItem& parent, parser::BackPointer& bp, double v) override;
  void add_y(parser::Chart& chart, parser::ChartItem& parent, parser::BackPointer& bp, double v) override;
  void add_punct_y(parser::Chart& chart, parser::ChartItem& parent, parser::BackPointer& bp, double v) override;
  void add_top(parser::Chart& chart, parser::ChartItem& parent, parser::ChartItem& child, double v) override;
  void punctuation_count(learning::CountsArray& counts, double value, const parser::Chart& chart,
                         const parser::ChartItem& parent, const parser::BackPointer& bp) override;

 private:
  [[nodiscard]] learning::Pair punct_prev(std::int64_t side, parser::Punctuation punctuation) const {
    return {side, punc(punctuation)};
  }

  void remap_recurse(parser::Chart& chart, parser::ChartItem& parent, const std::vector<std::int64_t>& new_tags,
                     const std::vector<std::int64_t>& new_words, const std::vector<data::Pos>& clusters);

  std::int64_t beta_ = 0;
  int lexicon_count_ = 0;
  learning::Pair beta_array_;
};

}  // namespace ccgi::models
