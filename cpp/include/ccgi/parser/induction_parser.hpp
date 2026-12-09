#pragma once

// CYK parsing with the induced grammar (CCGInduction.parser.CYKParser,
// InductionParser, InductionChart.getLex, Grammar.combine). While training,
// parsing also extends the grammar: pairs of categories that were never
// tried are combined with whatever the parse action allows.

#include <memory>
#include <vector>

#include "ccgi/config/configuration.hpp"
#include "ccgi/data/sentences.hpp"
#include "ccgi/grammar/grammar.hpp"
#include "ccgi/parser/chart.hpp"
#include "ccgi/util/thread_pool.hpp"

namespace ccgi::parser {

class InductionParser {
 public:
  /// The action decides how much of CCG may be used; Test and SupervisedTest
  /// parse with the rules that training kept and nothing else.
  InductionParser(grammar::Grammar& grammar, config::Action action);

  /// Fills the chart. chart.success() tells whether the sentence has a parse.
  /// A sentence that comes with derivations gets exactly those, and so does
  /// every sentence of a supervised parse.
  void parse(Chart& chart);
  /// The chart of the derivations the sentence came with (Chart.fromAUTO).
  void from_auto(Chart& chart);

  [[nodiscard]] bool test() const noexcept { return test_; }

 private:
  void cyk(Chart& chart);
  void lexical_cell(Chart& chart, int i);
  void binary_cell(Chart& chart, int i, int j);
  void lexical_items(Chart& chart, Cell& cell, int i);
  void combine(Chart& chart, Cell& cell, const Cell::Items& left, const Cell::Items& right,
               const grammar::RuleSet& rules);
  void unary(Chart& chart, Cell& cell, grammar::RuleType type);
  void check_for_success(Chart& chart);

  grammar::Grammar* grammar_;
  config::Action action_;
  bool test_;
};

/// May a rule join these children, given the punctuation they absorbed?
/// Punctuation attaches to a constituent only once it is complete
/// (Grammar.MaxProjectionPunctuation).
[[nodiscard]] bool max_projection_punctuation(const grammar::Rule& rule, const ChartItem& left,
                                              const ChartItem& right) noexcept;

using Charts = std::vector<std::unique_ptr<Chart>>;

/// Induction from trees (GrammarInductionFromTrees): parses every sentence
/// and, where a lexical functor has taken its argument, proposes for its
/// tag the category that first takes a constituent on the other side of
/// that argument as a further argument. The proposals go to
/// grammar.new_lex_cats(); the forests are not kept.
void induce_from_trees(grammar::Grammar& grammar, data::Sentences& corpus, config::Action action);

/// Parses the corpus with a parse action of the training regimen (B0 ...
/// B3Mod_B2TR_B0Else) and keeps the forests of the sentences that parse, in
/// corpus order. Arguments of categories are no longer complex from here on.
Charts parse_corpus(config::Configuration& configuration, grammar::Grammar& grammar, data::Sentences& corpus,
                    config::Action action);
/// The same, with a model that sees every step of the forests that are kept.
/// With a pool of several threads the sentences are parsed side by side,
/// every thread with a copy of the grammar that is merged back at the end;
/// the model sees the forests one after the other, in corpus order, so the
/// result does not depend on the number of threads.
Charts parse_corpus(config::Configuration& configuration, grammar::Grammar& grammar, data::Sentences& corpus,
                    config::Action action, ContextBuilder& contexts, util::ThreadPool* pool = nullptr);

}  // namespace ccgi::parser
