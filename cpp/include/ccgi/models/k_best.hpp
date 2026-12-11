#pragma once

// The K most probable derivations of a parsed sentence and their output
// (CCGInduction.parser.ChartItem.populateTopK and PointersToTree,
// Chart.viterbi and buildAUTORecurse).

#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "ccgi/data/sentence.hpp"
#include "ccgi/grammar/grammar.hpp"
#include "ccgi/models/model.hpp"
#include "ccgi/parser/chart.hpp"
#include "ccgi/parser/tree.hpp"

namespace ccgi::models {

/// The derivations of a successfully parsed chart in order of probability,
/// at most k of them; Tree::prob is the log probability of each subtree.
/// The trees start at TOP.
[[nodiscard]] std::vector<std::unique_ptr<parser::Tree>> k_best(const Model& model, const parser::Chart& chart,
                                                                int k);

/// A derivation in AUTO format (configuration.auto_type); the feature
/// structures of the tree must have been built.
[[nodiscard]] std::string auto_string(const parser::Tree& tree, const data::Sentence& sentence,
                                      const grammar::Grammar& grammar);

/// Fills sentence.json (created from the tokens when absent) with the k best
/// parses of the chart: derivation, dependencies and score. When a parse
/// cannot be turned into dependencies the sentence is left without parses
/// and the reason is returned.
std::optional<std::string> viterbi(const Model& model, const parser::Chart& chart, data::Sentence& sentence, int k);

}  // namespace ccgi::models
