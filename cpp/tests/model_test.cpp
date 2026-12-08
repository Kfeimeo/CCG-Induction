#include <gtest/gtest.h>

#include <cmath>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <vector>

#include "ccgi/grammar/grammar.hpp"
#include "ccgi/grammar/induction.hpp"
#include "ccgi/math/log.hpp"
#include "ccgi/hmm/bigram_model.hpp"
#include "ccgi/models/hdp_argument_model.hpp"
#include "ccgi/models/pcfg_model.hpp"
#include "golden.hpp"

namespace {

using namespace ccgi;
using config::Action;
namespace lg = math::log;

// A few sentences over the English tag set, parsed after two rounds of induction.
struct Corpus {
  config::Configuration configuration;
  data::Tagset tagset;
  data::WordTable words;
  grammar::Grammar grammar{configuration, tagset, words};
  std::filesystem::path file;
  std::unique_ptr<data::Sentences> sentences;
  parser::Charts charts;
  int tokens = 0;
  int marks = 0;

  explicit Corpus(const std::string& name) {
    configuration.alpha_power = {100, 100, 100, 100};
    configuration.lex_freq = 2;
    tagset.read_tag_mapping(test::repo_root() / "src/main/resources/english.pos.map");
    file = std::filesystem::temp_directory_path() / ("ccgi_model_test_" + name + ".conll");
    const std::vector<std::vector<std::string>> text{
        {"the/DT", "dog/NN", "barked/VBD", "./."},
        {"dogs/NNS", "chase/VBP", "the/DT", "cat/NN", "./."},
        {"the/DT", "old/JJ", "dog/NN", "slept/VBD", "./."},
        {"the/DT", "cat/NN", "saw/VBD", "the/DT", "dog/NN", "./."},
    };
    std::ofstream out(file, std::ios::binary);
    for (const auto& sentence : text) {
      int position = 0;
      for (const std::string& token : sentence) {
        const std::size_t slash = token.rfind('/');
        const std::string tag = token.substr(slash + 1);
        out << ++position << '\t' << token.substr(0, slash) << "\t_\t" << tag << '\t' << tag << "\tX\t_\n";
      }
      out << '\n';
    }
    out.close();
    sentences = std::make_unique<data::Sentences>(data::ReadContext{configuration, tagset, words, &grammar}, 1, 20,
                                                  std::vector<std::string>{file.string()});
    sentences->load_into_memory();
    grammar::learn_frequent_words(grammar, *sentences);
  }
  ~Corpus() { std::filesystem::remove(file); }

  void induce() {
    grammar.init();
    const std::vector<data::Pos> tags = tagset.tags();
    for (int round = 0; round < 2; ++round) {
      grammar::collect_seeds(grammar);
      sentences->reset_index();
      while (const data::Sentence* sentence = sentences->next()) {
        grammar::induce_from_tags(grammar, *sentence, {tags.begin(), tags.end()});
      }
      grammar.incorporate_new_rules();
    }
  }

  void parse(models::Model& model, util::ThreadPool* pool = nullptr) {
    for (learning::Distribution* distribution : model.distributions()) {
      model.prior_counts.add_dist(*distribution);
    }
    charts = parser::parse_corpus(configuration, grammar, *sentences, Action::B1Mod, model, pool);
    tokens = marks = 0;
    for (const auto& chart : charts) {
      for (int i = 0; i < chart->length(); ++i) {
        (tagset.is_punctuation(chart->sentence().tag(i)) ? marks : tokens) += 1;
      }
    }
  }
};

double sum(const learning::CountsArray& counts, const learning::Distribution& distribution) {
  double total = 0;
  for (const auto& [pair, value] : *counts.of(distribution)) {
    total += std::exp(value);
  }
  return total;
}

TEST(HDPArgumentModel, NeedsFourConcentrations) {
  Corpus corpus("concentrations");
  corpus.configuration.alpha_power = {1, 1, 1};
  EXPECT_THROW(models::HDPArgumentModel{corpus.grammar}, models::ModelError);
}

TEST(HDPArgumentModel, KnowsTheFrequentWords) {
  Corpus corpus("words");
  // "the" and "dog" are seen at least twice, like the full stop.
  EXPECT_TRUE(corpus.grammar.learned_words.contains(corpus.words.lex("the")));
  EXPECT_TRUE(corpus.grammar.learned_words.contains(corpus.words.lex("dog")));
  EXPECT_FALSE(corpus.grammar.learned_words.contains(corpus.words.lex("slept")));
}

TEST(HDPArgumentModel, ExpectedCountsAddUp) {
  Corpus corpus("counts");
  models::HDPArgumentModel model(corpus.grammar);
  corpus.induce();
  corpus.parse(model);
  ASSERT_EQ(corpus.charts.size(), 4U);
  model.prior_counts.prior_counts();
  model.init();
  ASSERT_TRUE(model.initialized);

  learning::CountsArray counts;
  for (const auto& chart : corpus.charts) {
    const double likelihood = model.inside(*chart);
    EXPECT_LT(likelihood, 0);
    EXPECT_EQ(chart->top->alpha, likelihood);
    model.outside(*chart);
    EXPECT_EQ(chart->top->beta, lg::kOne);
    // Each derivation starts with exactly one step from TOP.
    double top = lg::kZero;
    for (const parser::BackPointer& bp : chart->top->children) {
      top = lg::add(top, lg::mul(bp.left->alpha, bp.left->beta));
    }
    EXPECT_NEAR(top, likelihood, 1e-9);
    model.counts(*chart, counts);
  }
  const double sentences = static_cast<double>(corpus.charts.size());
  // Every derivation emits each token once and attaches each punctuation
  // mark once. As in the reference, the marks are counted as emissions too,
  // although they are generated where they attach; no distribution has a
  // context for those counts.
  const int emitted = corpus.tokens + corpus.marks;
  EXPECT_NEAR(sum(counts, model.p_tag), emitted, 1e-6);
  EXPECT_NEAR(sum(counts, model.base_tags), emitted, 1e-6);
  EXPECT_NEAR(sum(counts, model.p_word), emitted, 1e-6);
  EXPECT_NEAR(sum(counts, model.p_punct), corpus.marks, 1e-6);
  EXPECT_NEAR(sum(counts, model.base_punct), corpus.marks, 1e-6);
  // Arguments and combinators go together; with the words they are all the steps.
  EXPECT_NEAR(sum(counts, model.p_arg), sum(counts, model.p_comb), 1e-6);
  EXPECT_NEAR(sum(counts, model.p_type), sum(counts, model.p_arg) + emitted, 1e-6);
  EXPECT_GE(sum(counts, model.p_arg), sentences);

  // A second pass starts from scratch and gives the same scores.
  const double before = corpus.charts.front()->likelihood;
  EXPECT_EQ(model.inside(*corpus.charts.front()), before);
}

TEST(HDPArgumentModel, ExpectationMaximisationRaisesTheLikelihood) {
  Corpus corpus("em");
  models::HDPArgumentModel model(corpus.grammar);
  corpus.induce();
  corpus.parse(model);
  model.prior_counts.prior_counts();
  model.init();
  std::vector<double> likelihoods;
  models::inside_outside(corpus.charts, model, 1e-4, [&](double ll) { likelihoods.push_back(ll); });
  model.update();
  ASSERT_GE(likelihoods.size(), 2U);
  EXPECT_GT(likelihoods.back(), likelihoods.front());
  EXPECT_EQ(model.ll.size(), corpus.charts.size());

  // Switching to words: the first pass still scores with the tags ...
  double tags = 0;
  for (const auto& chart : corpus.charts) {
    tags += model.inside(*chart);
  }
  model.lexicalize();
  likelihoods.clear();
  models::inside_outside(corpus.charts, model, 1e-4, [&](double ll) { likelihoods.push_back(ll); });
  model.update();
  ASSERT_GE(likelihoods.size(), 2U);
  EXPECT_NEAR(likelihoods.front(), tags, 1e-9);
  // ... and from then on with the words, which are harder to predict.
  EXPECT_FALSE(model.lexical_transition);
  EXPECT_TRUE(model.lexicalized);
  EXPECT_LT(likelihoods[1], tags);
}

TEST(ArgumentModel, MaximumLikelihoodNeverGetsWorse) {
  Corpus corpus("mle");
  corpus.configuration.uniform_prior = true;
  models::ArgumentModel model(corpus.grammar);
  corpus.induce();
  corpus.parse(model);
  // With a uniform prior the model starts from the counts of the forests.
  model.prior_counts.prior_counts();
  model.init();
  std::vector<double> likelihoods;
  models::inside_outside(corpus.charts, model, 1e-6, [&](double ll) { likelihoods.push_back(ll); });
  ASSERT_GE(likelihoods.size(), 2U);
  for (std::size_t i = 1; i < likelihoods.size(); ++i) {
    EXPECT_GE(likelihoods[i], likelihoods[i - 1] - 1e-6);
  }
}

TEST(ArgumentModel, TestingLeavesTheModelAlone) {
  Corpus corpus("test");
  models::HDPArgumentModel model(corpus.grammar);
  corpus.induce();
  model.set_test(true);
  parser::ContextBuilder& contexts = model;
  parser::Chart chart(*corpus.sentences->all().front(), corpus.grammar);
  parser::InductionParser parser(corpus.grammar, Action::B1Mod);
  parser.parse(chart);
  chart.clean_forest(true, contexts);
  ASSERT_TRUE(chart.success());
  EXPECT_TRUE(model.p_type.contexts.empty());
  EXPECT_TRUE(model.base_tags.contexts.empty());
}

// The rules of a grammar with what is known about them.
std::string rules_of(const grammar::Grammar& g) {
  std::string text;
  for (const auto& [children, rules] : g.all_rules()) {
    for (const grammar::Rule& rule : rules) {
      text += g.rule_to_string(rule) + (g.required_rules.contains(rule) ? " required" : "") +
              (rule.is_binary() ? std::string(grammar::to_string(g.combination(rule.b, rule.c)))
                                : std::string(grammar::to_string(g.unary_check(rule.a, rule.b)))) +
              "\n";
    }
  }
  return text;
}

TEST(Threads, ParsingAndEstimationDoNotDependOnThem) {
  std::vector<std::string> grammars;
  std::vector<std::vector<double>> traces;
  std::vector<std::vector<double>> scores;
  for (const int threads : {1, 2, 5}) {
    Corpus corpus("threads" + std::to_string(threads));
    util::ThreadPool pool(threads);
    models::HDPArgumentModel model(corpus.grammar);
    corpus.induce();
    corpus.parse(model, &pool);
    ASSERT_EQ(corpus.charts.size(), 4U);
    grammars.push_back(rules_of(corpus.grammar) + std::to_string(corpus.grammar.categories().size()));
    model.prior_counts.prior_counts();
    model.init();
    std::vector<double> likelihoods;
    models::inside_outside(corpus.charts, model, 1e-5, [&](double ll) { likelihoods.push_back(ll); }, &pool);
    model.update();
    traces.push_back(std::move(likelihoods));
    std::vector<double> final_scores;
    for (const auto& chart : corpus.charts) {
      final_scores.push_back(chart->parses);
      final_scores.push_back(model.inside(*chart));
    }
    scores.push_back(std::move(final_scores));
  }
  for (std::size_t i = 1; i < grammars.size(); ++i) {
    EXPECT_EQ(grammars[i], grammars[0]);
    EXPECT_EQ(traces[i], traces[0]);  // bit for bit
    EXPECT_EQ(scores[i], scores[0]);
  }
}

// Starts the model from the counts of the forests and runs EM.
std::vector<double> estimate(Corpus& corpus, models::Model& model) {
  corpus.induce();
  corpus.parse(model);
  model.prior_counts.prior_counts();
  model.init();
  std::vector<double> likelihoods;
  models::inside_outside(corpus.charts, model, 1e-6, [&](double ll) { likelihoods.push_back(ll); });
  model.update();
  return likelihoods;
}

void expect_never_worse(const std::vector<double>& likelihoods) {
  ASSERT_GE(likelihoods.size(), 2U);
  EXPECT_GT(likelihoods.back(), likelihoods.front());
  for (std::size_t i = 1; i < likelihoods.size(); ++i) {
    EXPECT_GE(likelihoods[i], likelihoods[i - 1] - 1e-6);
  }
}

TEST(PCFGModel, MaximumLikelihoodNeverGetsWorse) {
  Corpus corpus("pcfg");
  corpus.configuration.uniform_prior = true;
  models::PCFGModel model(corpus.grammar);
  expect_never_worse(estimate(corpus, model));

  // Each derivation expands TOP once.
  learning::CountsArray counts;
  for (const auto& chart : corpus.charts) {
    model.inside(*chart);
    model.outside(*chart);
    model.counts(*chart, counts);
  }
  double top = 0;
  for (const auto& [pair, value] : *counts.of(model.p_expansion)) {
    if (pair.variable(0) == corpus.grammar.top) {
      top += std::exp(value);
    }
  }
  EXPECT_NEAR(top, static_cast<double>(corpus.charts.size()), 1e-6);
}

TEST(AAAI12Model, MaximumLikelihoodNeverGetsWorse) {
  Corpus corpus("aaai12");
  corpus.configuration.uniform_prior = true;
  models::AAAI12Model model(corpus.grammar);
  expect_never_worse(estimate(corpus, model));
  EXPECT_FALSE(model.p_emission.contexts.empty());
  EXPECT_FALSE(model.p_sister.contexts.empty());
}

TEST(AAAI12Model, StartsUniformWithoutPriorCounts) {
  Corpus corpus("aaai12uniform");
  models::AAAI12Model model(corpus.grammar);
  const std::vector<double> likelihoods = estimate(corpus, model);
  ASSERT_GE(likelihoods.size(), 2U);
  EXPECT_GT(likelihoods.back(), likelihoods.front());
}

struct Tagging {
  Corpus corpus;
  explicit Tagging(const std::string& name) : corpus(name) {
    corpus.configuration.num_clusters = 3;
    corpus.configuration.alpha_power = {1, 1};
    corpus.configuration.lex_freq = 2;
    corpus.grammar.learned_words.clear();
  }
};

TEST(BigramModel, KnowsTheFrequentRawWords) {
  Tagging t("hmmwords");
  const hmm::BigramModel model(*t.corpus.sentences, t.corpus.grammar);
  EXPECT_TRUE(t.corpus.grammar.learned_words.contains(t.corpus.words.lex("the")));
  EXPECT_FALSE(t.corpus.grammar.learned_words.contains(t.corpus.words.lex("slept")));
  const hmm::Trellis trellis = model.trellis(*t.corpus.sentences->all().front());
  ASSERT_EQ(trellis.length(), 4);  // the dog barked .
  EXPECT_EQ(trellis.word(0), t.corpus.words.lex("the"));
  EXPECT_EQ(trellis.word(2), t.corpus.words.lex("UNK"));
}

TEST(BigramModel, BaumWelchLowersTheNegativeLogLikelihood) {
  Tagging t("hmmtrain");
  hmm::BigramModel model(*t.corpus.sentences, t.corpus.grammar);
  model.init(7);
  ASSERT_TRUE(model.initialized);
  // Transitions start uniform: three clusters or the end of the sentence.
  EXPECT_NEAR(std::exp(model.p_transition(0, 1)), 0.25, 1e-9);
  EXPECT_NEAR(std::exp(model.p_transition(hmm::BigramModel::kBoundary, 1)), 1.0 / 3, 1e-9);

  std::vector<double> nll;
  const int rounds = model.train([&](double value) { nll.push_back(value); });
  EXPECT_EQ(static_cast<std::size_t>(rounds) + 1, nll.size());
  ASSERT_GE(nll.size(), 2U);
  EXPECT_LT(nll.back(), nll.front());
  EXPECT_EQ(model.ll.size(), t.corpus.sentences->size());

  // The same seed gives the same model.
  Tagging again("hmmtrain2");
  hmm::BigramModel same(*again.corpus.sentences, again.corpus.grammar);
  same.init(7);
  std::vector<double> nll2;
  same.train([&](double value) { nll2.push_back(value); });
  EXPECT_EQ(nll, nll2);
}

TEST(BigramModel, ViterbiTagsEveryToken) {
  Tagging t("hmmviterbi");
  hmm::BigramModel model(*t.corpus.sentences, t.corpus.grammar);
  model.init(3);
  model.train();
  model.viterbi();
  for (const auto& sentence : t.corpus.sentences->all()) {
    hmm::Trellis trellis = model.trellis(*sentence);
    const std::vector<int> path = model.best_path(trellis);
    ASSERT_EQ(static_cast<int>(path.size()), sentence->length());
    for (int i = 0; i < sentence->length(); ++i) {
      EXPECT_GE(path[static_cast<std::size_t>(i)], 0);
      EXPECT_LT(path[static_cast<std::size_t>(i)], 3);
      EXPECT_EQ(t.corpus.tagset.name(sentence->get(i).induced()), std::to_string(path[static_cast<std::size_t>(i)]));
    }
    // The best path is no better than all paths together.
    EXPECT_LE(trellis.final_state, 0);
  }

  // A second model can start from these tags.
  hmm::BigramModel from_tags(*t.corpus.sentences, t.corpus.grammar);
  from_tags.init_from_data();
  EXPECT_TRUE(from_tags.initialized);
  const data::LexicalToken& first = t.corpus.sentences->all().front()->get(0);
  const int cluster = std::stoi(t.corpus.tagset.name(first.induced()));
  EXPECT_GT(from_tags.p_emit(first.raw_word(), cluster), t.corpus.configuration.small_rule);
}

}  // namespace
