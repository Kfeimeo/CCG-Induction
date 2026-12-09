#pragma once

// Induction of lexical categories from adjacent tags
// (CCGInduction.grammar.GrammarInductionUtils and GrammarInductionFromTags).

#include <set>

#include "ccgi/ccg/category.hpp"
#include "ccgi/config/configuration.hpp"
#include "ccgi/data/sentence.hpp"
#include "ccgi/data/sentences.hpp"
#include "ccgi/grammar/grammar.hpp"

namespace ccgi::grammar {

/// May `base` take `argument` as a further argument?
[[nodiscard]] bool ok_argument(const config::Configuration& c, const ccg::Category& base,
                               const ccg::Category& argument);
[[nodiscard]] bool contains_modifier(const ccg::Category& category);
/// Within the arity limits for categories with and without modifiers.
[[nodiscard]] bool valid_category(const config::Configuration& c, const ccg::Category& category);
[[nodiscard]] bool sentential(const ccg::Category& category);
[[nodiscard]] bool sentential_argument(const ccg::Category& category);

// The four induction steps. `out` receives the new categories of the tag
// that is being extended.
void right_modify(const config::Configuration& c, CategorySet& out, const ccg::Category& right);  // right/right
void left_modify(const config::Configuration& c, CategorySet& out, const ccg::Category& left);    // left\left
void right_arg(const config::Configuration& c, CategorySet& out, const ccg::Category& left,
               const ccg::Category& right);  // left/right
void left_arg(const config::Configuration& c, CategorySet& out, const ccg::Category& left,
              const ccg::Category& right);  // right\left

/// Resets the lexicon of every non-punctuation tag to the categories whose
/// productions are still in the grammar (and proved valid once parsing started).
void collect_seeds(Grammar& grammar);

/// One round of induction on a sentence: every adjacent pair of tags proposes
/// new categories for those of its two tags that are in `tags_to_induce`.
void induce_from_tags(Grammar& grammar, const data::Sentence& sentence, const std::set<data::Pos>& tags_to_induce);

/// Induction with a per-token view: each token is extended for `rounds`
/// rounds against the seed categories of its two neighbours.
void induce_one_token_at_a_time(Grammar& grammar, data::Sentences& sentences,
                                const std::set<data::Pos>& protected_tags, int rounds);

/// Chooses the words the lexicalised model treats as themselves; the others
/// are an unknown word of their tag. With lexFreq, nounFreq and verbFreq of
/// at least 1 these are the words (nouns, verbs) seen that often; below 1
/// the most frequent ones up to that share of the tokens. Does nothing once
/// words are known (Experiment.kwords). `vocabulary`, when given, receives
/// the text of the vocabulary file: the words that were added.
void learn_frequent_words(Grammar& grammar, data::Sentences& sentences, std::string* vocabulary = nullptr);

}  // namespace ccgi::grammar
