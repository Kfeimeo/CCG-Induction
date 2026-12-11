#pragma once
// A run of the training regimen (CCGInduction.Main,
// experiments.Experiment, UnsupervisedInduction).
#include <functional>
#include <memory>
#include <optional>
#include <set>
#include <string>

#include "ccgi/config/configuration.hpp"
#include "ccgi/cuda/inside_outside.hpp"
#include "ccgi/data/sentences.hpp"
#include "ccgi/grammar/grammar.hpp"
#include "ccgi/models/model.hpp"
#include "ccgi/util/logger.hpp"
#include "ccgi/util/thread_pool.hpp"

namespace ccgi::experiments {

/// An action that cannot be performed: unknown here, or out of order.
class ExperimentError : public std::runtime_error {
 public:
  using std::runtime_error::runtime_error;
};

class Experiment {
 public:
  /// Output goes to configuration.folder, which is created.
  Experiment(config::Configuration configuration, util::Logger& logger);
  Experiment(const Experiment&) = delete;
  Experiment& operator=(const Experiment&) = delete;

  /// The whole training regimen.
  void run();
  void perform(config::Action action);

  [[nodiscard]] config::Configuration& configuration() noexcept { return c_; }
  [[nodiscard]] data::Tagset& tagset() noexcept { return tagset_; }
  [[nodiscard]] data::WordTable& words() noexcept { return words_; }
  [[nodiscard]] grammar::Grammar& grammar() noexcept { return grammar_; }
  [[nodiscard]] util::ThreadPool& pool() noexcept { return pool_; }
  /// Null before readTrainingFiles.
  [[nodiscard]] data::Sentences* corpus() noexcept { return corpus_.get(); }
  /// Null before the action that creates the model.
  [[nodiscard]] models::Model* model() noexcept { return model_.get(); }
  [[nodiscard]] parser::Charts& charts() noexcept { return charts_; }

  /// Called while actions run; for tools that look inside.
  struct Hooks {
    std::function<void()> model_initialised;       // before the first inside-outside
    models::LikelihoodListener likelihood;         // after every iteration of EM
  };
  Hooks hooks;

 private:
  models::Model& need_model(config::Action action);
  data::Sentences& need_corpus(config::Action action);
  void read_training_files();
  void learn_words();
  void read_lexicon(const std::string& file);
  void read_weighted_lexicon(const std::string& file);
  void read_type_changing(const std::string& file);
  void remap_tags();
  void run_tag_induction();
  void save();
  void load();
  void induce(const std::set<data::Pos>& tags);
  void parse(config::Action action);
  void inside_outside();
  void test(std::string_view base_filename, config::Action action);

  config::Configuration c_;
  util::Logger* logger_;
  data::Tagset tagset_;
  data::WordTable words_;
  grammar::Grammar grammar_;
  util::ThreadPool pool_;
  std::unique_ptr<data::Sentences> corpus_;
  std::unique_ptr<models::Model> model_;
  parser::Charts charts_;
  cuda::Session io_session_;  // encoded forests of charts_; destroyed before them
  double threshold_;
  std::optional<config::Action> last_parse_action_;
  std::set<data::Pos> read_cats_for_tag_;  // tags whose categories came from a lexicon file
  int vocab_count_ = 1;
  int test_iterations_ = 0;
  int save_iterations_ = 0;
  int induce_from_trees_ = 0;
};

}  // namespace ccgi::experiments
