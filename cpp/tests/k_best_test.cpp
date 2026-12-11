#include "ccgi/models/k_best.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <memory>
#include <set>
#include <string>
#include <vector>

#include "ccgi/math/log.hpp"
#include "ccgi/models/argument_model.hpp"
#include "ccgi/models/hdp_argument_model.hpp"
#include "ccgi/parser/dependencies.hpp"
#include "model_corpus.hpp"

namespace {

using namespace ccgi;
using test::Corpus;
namespace lg = math::log;

// A parsed corpus with a model after one step of expectation maximisation.
template <typename Model>
struct Trained {
  Corpus corpus;
  std::unique_ptr<Model> model;

  explicit Trained(const std::string& name) : corpus(name) {
    corpus.configuration.max_iterations = 2;
    model = std::make_unique<Model>(corpus.grammar);
    corpus.induce();
    corpus.parse(*model);
    model->prior_counts.prior_counts();
    model->init();
    models::inside_outside(corpus.charts, *model, 1e-3);
    model->update();
  }
};

template <typename Model>
void expect_all_derivations(const std::string& name) {
  Trained<Model> trained(name);
  int checked = 0;
  for (const auto& chart : trained.corpus.charts) {
    if (chart->parses > 20000) {
      continue;
    }
    const double likelihood = trained.model->inside(*chart);
    const int parses = static_cast<int>(chart->parses);
    const auto trees = models::k_best(*trained.model, *chart, parses + 10);
    // Every derivation once, the most probable first; together they are
    // what the inside pass sums.
    ASSERT_EQ(trees.size(), static_cast<std::size_t>(parses));
    double total = lg::kZero;
    std::set<std::string> shapes;
    for (std::size_t i = 0; i < trees.size(); ++i) {
      if (i > 0) {
        EXPECT_LE(trees[i]->prob, trees[i - 1]->prob);
      }
      total = lg::add(total, trees[i]->prob);
      EXPECT_EQ(trees[i]->rule.value().type, grammar::RuleType::TYPE_TOP);
      EXPECT_EQ(trees[i]->x, 0);
      EXPECT_EQ(trees[i]->y, chart->length() - 1);
      shapes.insert(trees[i]->to_string(trained.corpus.grammar));
    }
    EXPECT_NEAR(total, likelihood, 1e-9);
    // Normal form parses differ in their categories or their brackets.
    EXPECT_GT(shapes.size(), trees.size() / 2);

    // Fewer are the first of them.
    const auto three = models::k_best(*trained.model, *chart, 3);
    ASSERT_EQ(three.size(), std::min<std::size_t>(3, trees.size()));
    for (std::size_t i = 0; i < three.size(); ++i) {
      EXPECT_DOUBLE_EQ(three[i]->prob, trees[i]->prob);
    }
    checked += 1;
  }
  EXPECT_GE(checked, 2);
}

TEST(KBest, ArgumentModelEnumeratesEveryDerivation) {
  expect_all_derivations<models::ArgumentModel>("kbest_argument");
}

TEST(KBest, HdpModelEnumeratesEveryDerivation) { expect_all_derivations<models::HDPArgumentModel>("kbest_hdp"); }

TEST(KBest, NothingForAFailedParse) {
  Trained<models::HDPArgumentModel> trained("kbest_failed");
  parser::Chart chart(trained.corpus.charts.front()->sentence(), trained.corpus.grammar);
  EXPECT_TRUE(models::k_best(*trained.model, chart, 5).empty());
}

TEST(KBest, ViterbiWritesDerivationsAndDependencies) {
  Trained<models::HDPArgumentModel> trained("kbest_viterbi");
  Corpus& corpus = trained.corpus;
  corpus.configuration.conll_dependencies = config::CoNLLDependency::X1_CC___X1_X2;
  const parser::Chart& chart = *corpus.charts.front();
  data::Sentence& sentence = *corpus.sentences->all().at(static_cast<std::size_t>(chart.id()));
  sentence.json.reset();
  ASSERT_FALSE(models::viterbi(*trained.model, chart, sentence, 2));

  ASSERT_TRUE(sentence.json && sentence.json->syn_pars);
  const auto& parses = *sentence.json->syn_pars;
  ASSERT_EQ(parses.size(), 2u);
  EXPECT_EQ(sentence.json->parses, chart.parses);
  EXPECT_GE(parses[0].score, parses[1].score);
  const auto best = models::k_best(*trained.model, chart, 1);
  EXPECT_DOUBLE_EQ(parses[0].score, best.front()->prob);
  for (const data::JsonParse& parse : parses) {
    // "the dog barked ." : a derivation of S, without TOP, over four words.
    const std::string& derivation = parse.syn_par.value();
    EXPECT_EQ(derivation.rfind("(<T S ", 0), 0u) << derivation;
    for (const char* word : {" DT DT the ", " NN NN dog ", " VBD VBD barked ", " . . . "}) {
      EXPECT_NE(derivation.find(word), std::string::npos) << derivation;
    }
    EXPECT_EQ(std::count(derivation.begin(), derivation.end(), '('),
              std::count(derivation.begin(), derivation.end(), ')'));
    // The derivation can be read back and gives the same dependencies.
    const auto tree = parser::tree_from_auto(derivation, corpus.grammar);
    parser::feature_structure(*tree, ccg::DepType::CCG, corpus.grammar);
    const std::vector<data::PargDep> again = parser::ccg_dependencies(*tree, sentence, corpus.grammar);
    ASSERT_TRUE(parse.dep_parse);
    ASSERT_EQ(parse.dep_parse->size(), again.size());
    for (std::size_t i = 0; i < again.size(); ++i) {
      EXPECT_EQ(parse.dep_parse->at(i).value(), again[i]);
    }
    EXPECT_FALSE(again.empty());
    // One head for every word but the punctuation mark.
    ASSERT_TRUE(parse.conll_parse);
    EXPECT_EQ(parse.conll_parse->size(), 4u);
  }
}

}  // namespace
