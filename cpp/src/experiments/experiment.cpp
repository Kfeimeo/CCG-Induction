#include "ccgi/experiments/experiment.hpp"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <format>

#include "ccgi/grammar/induction.hpp"
#include "ccgi/io/text_file.hpp"
#include "ccgi/math/log.hpp"
#include "ccgi/models/hdp_argument_model.hpp"
#include "ccgi/models/pcfg_model.hpp"
#include "ccgi/parser/induction_parser.hpp"

namespace ccgi::experiments {

using config::Action;

Experiment::Experiment(config::Configuration configuration, util::Logger& logger)
    : c_(std::move(configuration)),
      logger_(&logger),
      grammar_(c_, tagset_, words_, &logger),
      pool_(c_.thread_count),
      threshold_(c_.threshold) {
  std::filesystem::create_directories(c_.folder);
}

void Experiment::run() {
  if (c_.source != config::Training::induction) {
    throw ExperimentError("Not ported: source=" + std::string(config::to_string(c_.source)));
  }
  for (const Action action : c_.training_regimen) {
    logger_->logln("Performing:", config::to_string(action));
    logger_->timestamp("Performing " + std::string(config::to_string(action)));
    perform(action);
  }
  logger_->timestamp("Finish");
  logger_->print_times();
}

models::Model& Experiment::need_model(Action action) {
  if (model_ == nullptr) {
    throw ExperimentError(std::string(config::to_string(action)) + " needs a model: name one earlier in the regimen");
  }
  return *model_;
}

data::Sentences& Experiment::need_corpus(Action action) {
  if (corpus_ == nullptr) {
    throw ExperimentError(std::string(config::to_string(action)) + " needs the corpus: readTrainingFiles comes first");
  }
  return *corpus_;
}

void Experiment::read_training_files() {
  if (c_.tagset && std::filesystem::exists(*c_.tagset)) {
    tagset_.read_tag_mapping(std::filesystem::path(*c_.tagset));
  }
  corpus_ = std::make_unique<data::Sentences>(data::ReadContext{c_, tagset_, words_, &grammar_}, c_.shortest_sentence,
                                              c_.longest_sentence, c_.train_files);
  // The words the lexicalised model knows (Experiment.kwords).
  if (grammar_.learned_words.empty() &&
      (c_.lex_freq != 0 || c_.noun_freq != 0 || c_.verb_freq != 0 || c_.func_freq != 0)) {
    logger_->logln("Computing word frequencies");
    std::string vocabulary;
    grammar::learn_frequent_words(grammar_, *corpus_, &vocabulary);
    io::TextWriter writer(std::filesystem::path(c_.folder) / std::format("Vocab.{}.txt.gz", vocab_count_++));
    writer.write(vocabulary);
    writer.close();
  }
}

void Experiment::induce(const std::set<data::Pos>& tags) {
  data::Sentences& corpus = need_corpus(Action::I);
  grammar::collect_seeds(grammar_);
  corpus.reset_index();
  while (const data::Sentence* sentence = corpus.next()) {
    grammar::induce_from_tags(grammar_, *sentence, tags);
  }
  corpus.reset_index();
}

void Experiment::parse(Action action) {
  models::Model& model = need_model(action);
  data::Sentences& corpus = need_corpus(action);
  last_parse_action_ = action;
  for (learning::Distribution* distribution : model.distributions()) {
    model.prior_counts.add_dist(*distribution);
  }
  charts_.clear();
  charts_ = parser::parse_corpus(c_, grammar_, corpus, action, model, &pool_);
  logger_->logln("Parsed:", std::format("{}/{}", charts_.size(), corpus.size()));
  threshold_ = c_.threshold;
  grammar_.print("Grammar.gz");
}

void Experiment::inside_outside() {
  models::Model& model = need_model(Action::IO);
  if (threshold_ == c_.threshold && !model.initialized) {
    logger_->logln("Initializing Model");
    model.prior_counts.prior_counts();
    model.init();
    grammar_.print("Grammar.gz");
    model.print("Init");
    if (hooks.model_initialised) {
      hooks.model_initialised();
    }
  }
  if (c_.train_k > 1 || c_.viterbi) {
    throw ExperimentError("Not ported: training on the k best parses (trainK > 1, viterbi)");
  }
  logger_->timestamp("Inside-Outside");
  double previous = math::log::kZero;
  models::inside_outside(
      charts_, model, threshold_,
      [&](double likelihood) {
        logger_->logln(std::format("nLL: {:11.2f}    (o-n)/o: {:11.10f}", -likelihood,
                                   std::abs((previous - likelihood) / previous)));
        previous = likelihood;
        if (hooks.likelihood) {
          hooks.likelihood(likelihood);
        }
      },
      &pool_);
  model.update();
  threshold_ /= 10;
  model.print("IO");
}

void Experiment::perform(Action action) {
  switch (action) {
    case Action::readTrainingFiles:
      read_training_files();
      break;
    case Action::MergeTrainTest:
      c_.train_files.insert(c_.train_files.end(), c_.test_files.begin(), c_.test_files.end());
      break;
    case Action::PCFGModel:
    case Action::AAAI12Model:
    case Action::ArgumentModel:
    case Action::HDPArgumentModel:
      if (action == Action::HDPArgumentModel) {
        model_ = std::make_unique<models::HDPArgumentModel>(grammar_);
      } else if (action == Action::ArgumentModel) {
        model_ = std::make_unique<models::ArgumentModel>(grammar_);
      } else if (action == Action::PCFGModel) {
        model_ = std::make_unique<models::PCFGModel>(grammar_);
      } else {
        model_ = std::make_unique<models::AAAI12Model>(grammar_);
      }
      if (c_.source == config::Training::induction) {
        grammar_.init();
      } else {
        grammar_.initialized = true;
      }
      charts_.clear();
      break;
    case Action::I: {
      models::Model& model = need_model(action);
      const std::vector<data::Pos> all = tagset_.tags();
      std::set<data::Pos> tags;
      for (const data::Pos tag : all) {
        if (read_cats_for_tag_.empty() || (!tagset_.is_punctuation(tag) && !read_cats_for_tag_.contains(tag))) {
          tags.insert(tag);
        }
      }
      if (tags.empty()) {
        return;
      }
      induce(tags);
      grammar_.incorporate_new_rules();
      grammar_.print("InducedGrammar.gz");
      model.print_lexicon();
      break;
    }
    case Action::IOneToken: {
      models::Model& model = need_model(action);
      grammar::induce_one_token_at_a_time(grammar_, need_corpus(action), read_cats_for_tag_, c_.one_token_rounds);
      const auto& fresh = grammar_.new_lex_cats();
      if (std::any_of(fresh.begin(), fresh.end(), [](const auto& entry) { return !entry.second.empty(); })) {
        grammar_.incorporate_new_rules();
      }
      grammar_.print("InducedGrammar.gz");
      model.print_lexicon();
      break;
    }
    case Action::B0:
    case Action::B1:
    case Action::B1Mod:
    case Action::B1ModTR:
    case Action::B2:
    case Action::B2Mod:
    case Action::B2ModTR:
    case Action::B3Mod_B2TR_B0Else:
      parse(action);
      break;
    case Action::IO:
      inside_outside();
      break;
    case Action::lexicalize: {
      auto* lexical = dynamic_cast<models::ArgumentModel*>(&need_model(action));
      if (lexical == nullptr) {
        throw ExperimentError("lexicalize needs an argument model");
      }
      lexical->lexicalize();
      threshold_ = c_.threshold;
      if (!last_parse_action_) {
        lexical->lexical_transition = false;
      }
      break;
    }
    case Action::PrintModel:
      need_model(action).print("Print");
      break;
    case Action::Test:
      logger_->logln("Test is not ported yet");
      break;
    default:
      throw ExperimentError("Not ported: " + std::string(config::to_string(action)));
  }
}

}  // namespace ccgi::experiments
