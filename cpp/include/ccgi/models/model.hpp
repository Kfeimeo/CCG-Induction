#pragma once

// A probability model over parse forests and its estimation with the
// inside-outside algorithm (CCGInduction.models.Model,
// CCGInduction.learning.InsideOutside).

#include <functional>
#include <stdexcept>
#include <vector>

#include "ccgi/grammar/grammar.hpp"
#include "ccgi/learning/distribution.hpp"
#include "ccgi/parser/chart.hpp"
#include "ccgi/parser/induction_parser.hpp"

namespace ccgi::cuda {
class Session;
}

namespace ccgi::models {

/// A state the model should never be in (Model.FailedModelAssertion).
class ModelError : public std::logic_error {
 public:
  using std::logic_error::logic_error;
};

class Model : public parser::ContextBuilder, public learning::DistributionOwner {
 public:
  explicit Model(grammar::Grammar& grammar) : parser::ContextBuilder(grammar, false) {}

  [[nodiscard]] grammar::Grammar& grammar() const noexcept { return *grammar_; }
  [[nodiscard]] const config::Configuration& configuration() const noexcept { return grammar_->configuration(); }
  [[nodiscard]] const std::vector<learning::Distribution*>& distributions() const noexcept { return distributions_; }

  /// Counts gathered while parsing; they start the model off.
  learning::CountsArray prior_counts;
  bool initialized = false;
  /// Log likelihood of every sentence of the last pass over the corpus.
  std::vector<double> ll;

  /// log P of a way of building an item.
  [[nodiscard]] virtual double prob(const parser::Chart& chart, const parser::ChartItem& parent,
                                    const parser::BackPointer& back_pointer) const = 0;
  /// Adds the expected count of a way of building an item.
  virtual void count(const parser::Chart& chart, const parser::ChartItem& parent,
                     const parser::BackPointer& back_pointer, double value, learning::CountsArray& counts) = 0;
  /// Estimates from the counts the distributions were given.
  virtual void update();
  virtual void init();
  [[nodiscard]] learning::Pair backoff(const learning::Pair& context,
                                       const learning::Distribution& distribution) const override;
  /// The variables of the context, and the outcome, as the grammar names them.
  [[nodiscard]] std::string pretty_cond(const learning::Pair& context,
                                        const learning::Distribution& distribution) const override;
  [[nodiscard]] std::string pretty_outcome(std::int64_t outcome,
                                           const learning::Distribution& distribution) const override;

  /// Writes every distribution into the output folder (Distribution::print);
  /// only with configuration.print_models_verbose.
  void print(std::string_view prefix);
  /// Writes Lexicon.gz: the tags each category is allowed for.
  void print_lexicon() const;

  /// The name of the action that creates the model.
  [[nodiscard]] virtual std::string_view kind() const noexcept = 0;
  /// What a saved model holds besides its distributions.
  virtual void save_state(io::ArchiveWriter& out) const;
  virtual void load_state(io::ArchiveReader& in);

  /// Inside log probabilities of the forest; sets and returns chart.likelihood.
  double inside(parser::Chart& chart) const;
  /// Outside log probabilities; after inside().
  void outside(parser::Chart& chart) const;
  /// Expected counts of every step of the forest; after outside(). Like
  /// inside and outside this only reads the model: charts can be scored
  /// side by side.
  void counts(parser::Chart& chart, learning::CountsArray& counts);

 protected:
  std::vector<learning::Distribution*> distributions_;

 private:
  void inside_recurse(const parser::Chart& chart, parser::ChartItem& parent) const;
  void outside_recurse(const parser::Chart& chart, parser::ChartItem& parent) const;
  void counts_recurse(const parser::Chart& chart, parser::ChartItem& parent, learning::CountsArray& counts);
};

/// Called with the log likelihood of the corpus after every iteration.
using LikelihoodListener = std::function<void(double)>;

/// Expectation maximisation until the likelihood changes by less than the
/// threshold (relative), or configuration.max_iterations. The counts of the
/// last iteration are left in the distributions: the caller updates the
/// model once more (Model.InsideOutside).
///
/// With a pool the sentences are scored side by side. Counts are summed
/// within fixed blocks of sentences and the blocks added in corpus order,
/// so the result is the same for any number of threads.
///
/// Unless configuration.io_backend is recursive the forests are scored in
/// batches instead: see ccgi/cuda/inside_outside.hpp. `notes` then gets
/// lines on the size of the batches and where the time went, and a
/// `session` keeps the batches for the next call (it needs the pool).
void inside_outside(const parser::Charts& charts, Model& model, double threshold,
                    const LikelihoodListener& listener = {}, util::ThreadPool* pool = nullptr,
                    std::vector<std::string>* notes = nullptr, cuda::Session* session = nullptr);

/// One pass of the above: scores every chart, fills model.ll and returns
/// the expected counts.
learning::CountsArray expected_counts(const parser::Charts& charts, Model& model, util::ThreadPool& pool);

}  // namespace ccgi::models
