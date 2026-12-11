#pragma once

// Part-of-speech induction with a bigram hidden Markov model
// (CCGInduction.hmm.BigramModel, BaumWelch, Trellis, State, Viterbi).
// Tags are clusters 0 .. K-1; -1 stands for the sentence boundary.

#include <cstdint>
#include <functional>
#include <string>
#include <string_view>
#include <vector>

#include "ccgi/data/sentences.hpp"
#include "ccgi/grammar/grammar.hpp"
#include "ccgi/learning/distribution.hpp"

namespace ccgi::hmm {

/// The words of a sentence with forward and backward scores per cluster.
class Trellis {
 public:
  Trellis(std::vector<std::int64_t> words, int clusters);

  [[nodiscard]] int length() const noexcept { return static_cast<int>(words_.size()); }
  [[nodiscard]] std::int64_t word(int position) const { return words_[static_cast<std::size_t>(position)]; }
  [[nodiscard]] double alpha(int position, int cluster) const { return alpha_[index(position, cluster)]; }
  [[nodiscard]] double beta(int position, int cluster) const { return beta_[index(position, cluster)]; }
  void add_alpha(int position, int cluster, double value);
  void add_beta(int position, int cluster, double value);
  void set_alpha(int position, int cluster, double value) { alpha_[index(position, cluster)] = value; }
  void clear();

  double final_state;  // log likelihood from the forward pass
  double start_state;  // ... and from the backward pass

 private:
  [[nodiscard]] std::size_t index(int position, int cluster) const {
    return static_cast<std::size_t>(position) * static_cast<std::size_t>(clusters_) +
           static_cast<std::size_t>(cluster);
  }
  std::vector<std::int64_t> words_;
  int clusters_;
  std::vector<double> alpha_;
  std::vector<double> beta_;
};

class BigramModel final : public learning::DistributionOwner {
 public:
  static constexpr int kBoundary = -1;
  static constexpr int kMaxRounds = 2000;

  /// Reads the corpus into memory and picks the known words: those seen at
  /// least lexFreq times. The others are one unknown word.
  BigramModel(data::Sentences& sentences, grammar::Grammar& grammar);

  learning::PYDistribution p_tag_prev;  // cluster | previous cluster
  learning::PYDistribution p_word_tag;  // word | cluster
  bool initialized = false;
  /// Log likelihood of every sentence of the last round.
  std::vector<double> ll;

  /// Random emissions for the known words, uniform transitions.
  void init(std::uint64_t seed = 0);
  /// Starts from the clusters the corpus comes with (the induced tags).
  void init_from_data();
  /// Baum-Welch until the negative log likelihood improves by less than the
  /// threshold of the configuration (relative); returns the number of rounds.
  /// The listener gets the negative log likelihood of every round.
  int train(const std::function<void(double)>& listener = {});
  /// Gives every token its most likely cluster as induced tag.
  void viterbi();
  void update();

  [[nodiscard]] double p_transition(int current, int next) const { return p_tag_prev.p({current}, next); }
  [[nodiscard]] double p_emit(std::int64_t word, int cluster) const { return p_word_tag.p({cluster}, word); }
  [[nodiscard]] learning::Pair backoff(const learning::Pair& context,
                                       const learning::Distribution& distribution) const override;
  [[nodiscard]] std::string pretty_cond(const learning::Pair& context,
                                        const learning::Distribution& distribution) const override;
  [[nodiscard]] std::string pretty_outcome(std::int64_t outcome,
                                           const learning::Distribution& distribution) const override;
  /// The text printouts of both distributions (printModelsVerbose).
  void print(std::string_view prefix);
  /// The distributions as a file of this program, and back. The corpus and
  /// the known words are those of the run that loads.
  void save(const std::string& file) const;
  void load(const std::string& file);
  [[nodiscard]] std::vector<int> best_path(Trellis& trellis) const;
  [[nodiscard]] Trellis trellis(const data::Sentence& sentence) const;
  [[nodiscard]] int clusters() const noexcept { return clusters_; }

 private:
  void learn_words();
  void create_contexts();
  void forward(Trellis& trellis);
  void backward(Trellis& trellis) const;
  void counts(const Trellis& trellis, learning::CountsArray& counts);

  data::Sentences* sentences_;
  grammar::Grammar* grammar_;
  int clusters_;
  std::int64_t unk_;
  std::vector<Trellis> data_;
};

}  // namespace ccgi::hmm
