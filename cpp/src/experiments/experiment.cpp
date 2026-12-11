#include "ccgi/experiments/experiment.hpp"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <format>
#include <limits>
#include <unordered_map>

#include "ccgi/grammar/induction.hpp"
#include "ccgi/hmm/bigram_model.hpp"
#include "ccgi/io/text_file.hpp"
#include "ccgi/math/log.hpp"
#include "ccgi/models/hdp_argument_model.hpp"
#include "ccgi/models/k_best.hpp"
#include "ccgi/models/model_file.hpp"
#include "ccgi/models/pcfg_model.hpp"
#include "ccgi/parser/induction_parser.hpp"
#include "ccgi/util/java_text.hpp"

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

// Tag induction with the bigram HMM (experiments.TagInduction): the corpus
// is read at once, and the regimen only knows the actions below; Java
// passes over the others without a word.
void Experiment::run_tag_induction() {
  corpus_ = std::make_unique<data::Sentences>(data::ReadContext{c_, tagset_, words_, &grammar_}, c_.shortest_sentence,
                                              c_.longest_sentence, c_.train_files);
  hmm::BigramModel model(*corpus_, grammar_);
  const auto save = [&] {
    if (c_.save_model_file.find(c_.folder) == std::string::npos) {
      c_.save_model_file = c_.folder + "/" + c_.save_model_file;
    }
    const std::string file = c_.save_model_file + std::to_string(++save_iterations_);
    model.save(file);
    logger_->logln("Saved:", file);
  };
  for (const Action action : c_.training_regimen) {
    logger_->logln("Performing:", config::to_string(action));
    logger_->timestamp("Performing " + std::string(config::to_string(action)));
    switch (action) {
      case Action::LoadLexicon:
        model.init_from_data();
        break;
      case Action::InduceTags: {
        double previous = math::log::kZero;
        model.train([&](double nll) {
          logger_->logln(std::format("nLL: {:11.2f}    (o-n)/o: {:11.10f}", nll, std::abs((previous - nll) / previous)));
          previous = nll;
          if (hooks.likelihood) {
            hooks.likelihood(-nll);
          }
        });
        break;
      }
      case Action::PrintModel:
        model.print("Model");
        break;
      case Action::Load:
        if (!std::filesystem::exists(c_.load_model_file)) {
          throw ExperimentError("Model file does not exist: " + c_.load_model_file);
        }
        model.load(c_.load_model_file);
        break;
      case Action::Viterbi:
        model.viterbi();
        corpus_->write_to_disk(c_.folder + "/tagged.json.gz");
        save();  // Java falls through to Save
        break;
      case Action::Save:
        save();
        break;
      default:
        break;
    }
  }
}

void Experiment::run() {
  if (c_.source == config::Training::supervised) {
    throw ExperimentError("Not ported: source=supervised");
  }
  if (c_.source == config::Training::tagInduction) {
    run_tag_induction();
    logger_->timestamp("Finish");
    logger_->print_times();
    return;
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
  learn_words();
}

// The words the lexicalised model knows (Experiment.kwords).
void Experiment::learn_words() {
  if (corpus_ == nullptr || !grammar_.learned_words.empty() ||
      (c_.lex_freq == 0 && c_.noun_freq == 0 && c_.verb_freq == 0 && c_.func_freq == 0)) {
    return;
  }
  logger_->logln("Computing word frequencies");
  std::string vocabulary;
  grammar::learn_frequent_words(grammar_, *corpus_, &vocabulary);
  io::TextWriter writer(std::filesystem::path(c_.folder) / std::format("Vocab.{}.txt.gz", vocab_count_++));
  writer.write(vocabulary);
  writer.close();
}

namespace {

// The lines of a text file, without the ones that are empty.
std::vector<std::vector<std::string>> fields_of(const std::string& file) {
  std::vector<std::vector<std::string>> rows;
  io::LineReader reader{std::filesystem::path(file)};
  std::string line;
  while (reader.next(line)) {
    std::vector<std::string> fields = util::java_split_whitespace(util::java_trim(line));
    if (!fields.empty() && !(fields.size() == 1 && fields[0].empty())) {
      rows.push_back(std::move(fields));
    }
  }
  return rows;
}

const std::string& field(const std::vector<std::string>& row, std::size_t index, const std::string& file) {
  if (index >= row.size()) {
    throw ExperimentError("A line of " + file + " has too few fields");
  }
  return row[index];
}

}  // namespace

// LoadLexicon: lines "p(category | tag)  category  tag", as PruneLexicon
// writes them. The categories of a tag in the file replace the induced ones.
void Experiment::read_lexicon(const std::string& file) {
  data::Sentences& corpus = need_corpus(Action::LoadLexicon);
  corpus.reset_index();
  while (corpus.next() != nullptr) {
  }
  corpus.reset_index();

  grammar::CategorySet lexical;
  std::map<data::Pos, std::vector<ccg::Category>> of_tag;
  for (const std::vector<std::string>& row : fields_of(file)) {
    const double conditional = util::java_parse_double(field(row, 0, file));
    const data::Pos tag = tagset_.intern(field(row, 2, file));
    std::vector<ccg::Category>& categories = of_tag[tag];
    const std::optional<ccg::Category> category = grammar_.parse(field(row, 1, file));
    if (!category) {
      throw ExperimentError("Invalid Category: " + row[1]);
    }
    lexical.insert(*category);
    if (tagset_.is_punctuation(tag) || tagset_.is_conjunction(tag) || conditional >= c_.cond_prob_threshold) {
      categories.push_back(*category);
    }
  }
  grammar_.create_type_raised_categories(lexical);
  for (const auto& [tag, categories] : of_tag) {
    const std::int64_t lex = grammar_.lex(tagset_.name(tag));
    grammar::RuleSet read;
    grammar_.lex_cats()[tag].clear();
    for (const ccg::Category& category : categories) {
      const std::optional<grammar::Rule> rule =
          grammar_.create_rule(grammar_.nt(category), lex, grammar::RuleType::PRODUCTION);
      if (!rule) {
        throw ExperimentError("Not a lexical category: " + grammar_.to_string(category));
      }
      grammar_.set_unary_check(rule->a, rule->b, grammar::Valid::Valid);
      grammar_.lex_cats()[tag].insert(category);
      read_cats_for_tag_.insert(tag);
      read.insert(*rule);
    }
    const grammar::RuleSet all = grammar_.rules(lex);
    for (const grammar::Rule& induced : all) {
      if (!read.contains(induced)) {
        grammar_.set_unary_check(induced.a, induced.b, grammar::Valid::Invalid);
      }
    }
  }
}

// LoadWeightedLexicon: lines "count  category  tag" become counts of the
// tags of a category.
void Experiment::read_weighted_lexicon(const std::string& file) {
  auto* model = dynamic_cast<models::ArgumentModel*>(&need_model(Action::LoadWeightedLexicon));
  if (model == nullptr) {
    throw ExperimentError("LoadWeightedLexicon needs an argument model");
  }
  constexpr double kEpsilon = -20;  // Configuration.EPSILON
  for (const std::vector<std::string>& row : fields_of(file)) {
    const std::optional<ccg::Category> category = grammar_.parse(field(row, 1, file));
    if (!category) {
      throw ExperimentError("Invalid Category: " + row[1]);
    }
    const data::Pos tag = tagset_.intern(field(row, 2, file));
    const double count = util::java_parse_double(row[0]);
    if (count > 0) {
      // As in Java the context is (category, LEX), not the (category) that
      // the model asks for when it emits a tag.
      model->p_tag.accumulate_count(
          learning::Pair(grammar_.lex(tagset_.name(tag)), learning::Pair{grammar_.nt(*category), model->lex}),
          std::log(count));
    }
  }
  std::vector<learning::Pair> known;
  for (const auto& [pair, count] : model->p_tag.counts) {
    known.push_back(pair);
  }
  for (const learning::Pair& pair : known) {
    model->p_tag.accumulate_count(pair, kEpsilon);
  }
  model->p_tag.update_variational();
}

// readTypeChanging: lines "child parent" of categories; lines that start
// with # are comments.
void Experiment::read_type_changing(const std::string& file) {
  for (const std::vector<std::string>& row : fields_of(file)) {
    if (row[0].starts_with("#")) {
      continue;
    }
    const std::optional<ccg::Category> child = grammar_.parse(row[0]);
    const std::optional<ccg::Category> parent = grammar_.parse(field(row, 1, file));
    if (!child || !parent) {
      throw ExperimentError("Invalid Category in " + file + ": " + row[0] + " " + row[1]);
    }
    static_cast<void>(
        grammar_.create_supervised_rule(grammar_.nt(*parent), grammar_.nt(*child), grammar::RuleType::TYPE_CHANGE));
  }
}

// RemapTags: every word gets the tag a file of clusters gives it. The
// lexical categories of the old tags, weighted by the parses of the model,
// become the categories of the new ones, and the corpus is parsed again.
void Experiment::remap_tags() {
  auto* model = dynamic_cast<models::HDPArgumentModel*>(&need_model(Action::RemapTags));
  if (model == nullptr) {
    throw ExperimentError("RemapTags needs the HDPArgumentModel");
  }
  data::Sentences& corpus = need_corpus(Action::RemapTags);
  if (!c_.bmmm_clusters) {
    throw ExperimentError("RemapTags needs BMMMClusters");
  }
  if (!last_parse_action_) {
    throw ExperimentError("RemapTags comes after the corpus was parsed");
  }
  std::map<std::int64_t, data::Pos> cluster_of;  // by word as written
  for (const std::vector<std::string>& row : fields_of(*c_.bmmm_clusters)) {
    const data::Pos tag = tagset_.intern(field(row, 1, *c_.bmmm_clusters));
    cluster_of[grammar_.lex(row[0])] = tag;
    tagset_.add_tag(tag);
  }
  const auto cluster = [&](const data::LexicalToken& token) {
    const auto found = cluster_of.find(token.raw_word());
    if (found == cluster_of.end()) {
      throw ExperimentError("No cluster in " + *c_.bmmm_clusters + " for " + words_.word(token.raw_word()));
    }
    return found->second;
  };

  for (const data::Pos tag : tagset_.tags()) {
    if (tagset_.is_punctuation(tag)) {
      continue;
    }
    const grammar::RuleSet rules = grammar_.rules(grammar_.lex(tagset_.name(tag)));
    for (const grammar::Rule& rule : rules) {
      grammar_.set_unary_check(rule.a, rule.b, grammar::Valid::Invalid);
    }
    grammar_.new_lex_cats()[tag].clear();
    grammar_.lex_cats()[tag].clear();
  }
  c_.uniform_prior = true;  // so that the emissions are counted
  model->prior_counts.clear();
  for (const std::unique_ptr<parser::Chart>& chart : charts_) {
    const auto n = static_cast<std::size_t>(chart->length());
    std::vector<std::int64_t> new_tags(n);
    std::vector<std::int64_t> new_words(n);
    std::vector<data::Pos> clusters(n);
    for (std::size_t i = 0; i < n; ++i) {
      const data::LexicalToken& token = chart->sentence().get(static_cast<int>(i));
      clusters[i] = cluster(token);
      const std::string name = tagset_.name(clusters[i]);
      new_tags[i] = grammar_.lex(name);
      new_words[i] = grammar_.learned_words.contains(token.word()) ? chart->words()[i] : grammar_.lex("UNK:" + name);
    }
    model->remap_emissions(*chart, new_tags, new_words, clusters);
  }
  logger_->logln("Updating Tag distributions");
  model->prior_counts.update_changed_distributions();
  model->print("remap");
  model->initialized = true;

  charts_.clear();
  grammar_.incorporate_new_rules();
  for (const std::unique_ptr<data::Sentence>& sentence : corpus.all()) {
    for (int i = 0; i < sentence->length_with_punct(); ++i) {
      data::LexicalToken& token = sentence->get_with_punct(i);
      if (!tagset_.is_punctuation(token.tag(c_.tag_type))) {
        token.set_tag(c_.tag_type, cluster(token));
        token.set_word(token.word_or_tag(grammar_.learned_words, words_, tagset_, c_.tag_type));
      }
    }
  }
  parse(*last_parse_action_);
  model->new_sticks();
  model->delexicalize();
}

void Experiment::save() {
  const models::Model& model = need_model(Action::Save);
  if (c_.save_model_file.find(c_.folder) == std::string::npos) {
    c_.save_model_file = c_.folder + "/" + c_.save_model_file;
  }
  const std::string file = c_.save_model_file + std::to_string(++save_iterations_);
  models::save_model(file, model, save_iterations_);
  logger_->logln("Saved:", file);
}

void Experiment::load() {
  const std::string& file = c_.load_model_file;
  if (!std::filesystem::exists(file)) {
    throw ExperimentError("Model file does not exist: " + file);
  }
  logger_->logln("Loading model " + file);
  // What was built on the grammar so far goes with it.
  charts_.clear();
  model_.reset();
  models::LoadedModel loaded = models::load_model(file, grammar_);
  model_ = std::move(loaded.model);
  save_iterations_ = loaded.save_iterations;
  learn_words();
  model_->print("loaded");
  grammar_.print("loaded");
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
  // Induction from trees (ITr): more categories from parses with the
  // grammar so far, before the parse that is kept.
  while (induce_from_trees_ > 0) {
    const std::vector<data::Pos> all = tagset_.tags();
    induce({all.begin(), all.end()});
    parser::induce_from_trees(grammar_, corpus, action);
    grammar_.incorporate_new_rules();
    model.print_lexicon();
    induce_from_trees_ -= 1;
  }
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
  std::vector<std::string> notes;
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
      &pool_, &notes, &io_session_);
  for (const std::string& note : notes) {
    logger_->logln(note);
  }
  model.update();
  threshold_ /= 10;
  model.print("IO");
}

void Experiment::test(std::string_view base_filename, Action action) {
  models::Model& model = need_model(action);
  logger_->timestamp("Testing");
  // Parsing must not change what training goes on with.
  const bool complex_args = c_.complex_args;
  const bool first_prepare = grammar_.first_prepare;
  int document = 1;
  for (const std::string& test_file : c_.test_files) {
    // Read anew for every test: parses written into the sentences must not
    // be taken for given derivations the next time.
    const auto corpus = std::make_unique<data::Sentences>(data::ReadContext{c_, tagset_, words_, &grammar_}, 0,
                                                          std::numeric_limits<int>::max(),
                                                          std::vector<std::string>{test_file});
    const std::filesystem::path file =
        std::filesystem::path(c_.folder) / std::format("{}.{}.{}.JSON.gz", base_filename, test_iterations_, document);
    grammar_.print("loadedTest");
    logger_->logln("Printing V&C files for", file.string());
    std::vector<data::Sentence*> sentences;
    std::unordered_map<const data::Sentence*, std::size_t> position;
    corpus->reset_index();
    while (data::Sentence* sentence = corpus->next()) {
      position.emplace(sentence, sentences.size());
      sentences.push_back(sentence);
    }
    // The sentences that parse (and are no longer than longestTestSentence).
    const parser::Charts charts = parser::parse_corpus(c_, grammar_, *corpus, action, model, &pool_);
    std::vector<std::optional<std::string>> errors(charts.size());
    pool_.run(charts.size(), [&](std::size_t index, int) {
      parser::Chart& chart = *charts[index];
      model.inside(chart);
      errors[index] = models::viterbi(model, chart, *sentences[position.at(&chart.sentence())], c_.test_k);
    });
    for (std::size_t index = 0; index < charts.size(); ++index) {
      if (errors[index]) {
        logger_->logln("No parse written for sentence", std::format("{}: {}", charts[index]->id(), *errors[index]));
      }
    }
    io::TextWriter writer(file);
    for (data::Sentence* sentence : sentences) {
      sentence->create_json(words_, tagset_);
      writer.write(sentence->json->to_string());
      writer.write("\n");
    }
    writer.close();
    logger_->logln("Parsed:", std::format("{}/{}", charts.size(), sentences.size()));
    ++document;
  }
  ++test_iterations_;
  model.set_test(false);
  c_.complex_args = complex_args;
  grammar_.first_prepare = first_prepare;
}

void Experiment::perform(Action action) {
  if (action != Action::IO) {
    io_session_.reset();  // the forests kept are those of the last parse, as the model saw them
  }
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
      model_ = models::make_model(config::to_string(action), grammar_);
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
    case Action::LoadLexicon:
      read_lexicon(c_.saved_lexicon);
      need_model(action).print_lexicon();
      break;
    case Action::LoadWeightedLexicon: {
      models::Model& model = need_model(action);
      model.prior_counts.prior_counts();
      model.init();
      read_weighted_lexicon(c_.saved_lexicon);
      break;
    }
    case Action::readTypeChanging:
      if (!c_.type_changing_rules) {
        throw ExperimentError("readTypeChanging needs typeChangingRules");
      }
      read_type_changing(*c_.type_changing_rules);
      break;
    case Action::RemapTags:
      remap_tags();
      break;
    case Action::ITr:
      induce_from_trees_ += 1;
      c_.complex_args = true;
      break;
    case Action::PruneLexicon: {
      auto* hdp = dynamic_cast<models::HDPArgumentModel*>(&need_model(action));
      if (hdp == nullptr) {
        throw ExperimentError("PruneLexicon needs the HDPArgumentModel");
      }
      hdp->disallow_low_cond_prob_cats();
      break;
    }
    case Action::TrimDistributions:
      // HDPArgumentModel.trimDistributions looks up the count of a context
      // where only counts of outcomes are kept and stops with a
      // NullPointerException: there is no behaviour to port.
      throw ExperimentError("TrimDistributions does not work in the Java version either and is not ported");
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
    case Action::Save:
      save();
      break;
    case Action::Load:
      load();
      break;
    case Action::Test:
      test("Test", action);
      break;
    default:
      throw ExperimentError("Not ported: " + std::string(config::to_string(action)));
  }
}

}  // namespace ccgi::experiments
