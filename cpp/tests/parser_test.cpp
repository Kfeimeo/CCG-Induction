#include <gtest/gtest.h>

#include <filesystem>
#include <fstream>
#include <set>
#include <string>
#include <vector>

#include "ccgi/grammar/grammar.hpp"
#include "ccgi/grammar/induction.hpp"
#include "golden.hpp"

#ifdef CCGI_ENABLE_MODULES
import ccgi.parser;
#else
#include "ccgi/parser/chart.hpp"
#include "ccgi/parser/induction_parser.hpp"
#endif

namespace {

using namespace ccgi;
using config::Action;
using grammar::Rule;
using grammar::RuleDirection;
using grammar::RuleType;
using grammar::Valid;
using parser::Chart;
using parser::ChartItem;
using parser::Punctuation;

// One token: its tag and the entity it belongs to ("_" for none).
struct Token {
  std::string tag;
  std::string entity = "_";
};

// A one sentence corpus over the English tag set with the lexicon that
// two rounds of induction give it.
struct World {
  config::Configuration configuration;
  data::Tagset tagset;
  data::WordTable words;
  grammar::Grammar grammar{configuration, tagset, words};
  std::filesystem::path file;
  std::unique_ptr<data::Sentences> corpus;

  explicit World(const std::vector<Token>& tokens, const std::string& name) {
    tagset.read_tag_mapping(test::repo_root() / "src/main/resources/english.pos.map");
    file = std::filesystem::temp_directory_path() / ("ccgi_parser_test_" + name + ".conll");
    std::ofstream out(file, std::ios::binary);
    for (std::size_t i = 0; i < tokens.size(); ++i) {
      const std::string word = tokens[i].tag == "." ? "." : "w" + std::to_string(i);
      out << i + 1 << '\t' << word << "\t_\t" << tokens[i].tag << '\t' << tokens[i].tag << "\tX\t"
          << tokens[i].entity << '\n';
    }
    out.close();
    corpus = std::make_unique<data::Sentences>(data::ReadContext{configuration, tagset, words, &grammar}, 1, 20,
                                               std::vector<std::string>{file.string()});
    corpus->load_into_memory();
    corpus->reset_index();
  }
  ~World() { std::filesystem::remove(file); }

  void induce(int rounds) {
    grammar.init();
    grammar::collect_seeds(grammar);
    const std::vector<data::Pos> tags = tagset.tags();
    for (int round = 0; round < rounds; ++round) {
      while (const data::Sentence* sentence = corpus->next()) {
        grammar::induce_from_tags(grammar, *sentence, {tags.begin(), tags.end()});
      }
      corpus->reset_index();
      grammar.incorporate_new_rules();
    }
  }
  const data::Sentence& sentence() const { return *corpus->all().front(); }
};

std::set<const ChartItem*> reachable(const Chart& chart) {
  std::set<const ChartItem*> seen;
  std::vector<const ChartItem*> stack{chart.top};
  while (!stack.empty()) {
    const ChartItem* item = stack.back();
    stack.pop_back();
    if (!seen.insert(item).second) {
      continue;
    }
    for (const parser::BackPointer& bp : item->children) {
      stack.push_back(bp.left);
      if (bp.right != nullptr) {
        stack.push_back(bp.right);
      }
    }
  }
  return seen;
}

TEST(Cell, KeepsOneItemPerEquivalenceClass) {
  World w({{"NN"}}, "cell");
  Chart chart(w.sentence(), w.grammar);
  parser::Cell& cell = chart.new_cell(0, 0);
  EXPECT_TRUE(cell.empty());
  ChartItem* first = chart.new_item(cell, 7, RuleType::FW_APPLY, 0);
  EXPECT_EQ(cell.add(first), first);
  // Equal in category, rule type, arity and punctuation: the same item.
  EXPECT_EQ(cell.add(chart.new_item(cell, 7, RuleType::FW_APPLY, 0)), first);
  ChartItem* composed = cell.add(chart.new_item(cell, 7, RuleType::FW_COMPOSE, 1));
  ChartItem* punctuated = cell.add(chart.new_item(cell, 7, RuleType::FW_APPLY, 0, Punctuation::BW));
  ChartItem* other = cell.add(chart.new_item(cell, 8, RuleType::FW_APPLY, 0));
  EXPECT_EQ(cell.values().size(), 4u);
  EXPECT_EQ(cell.cats().size(), 2u);
  EXPECT_EQ(cell.find(7, RuleType::FW_COMPOSE, 1, Punctuation::None), composed);
  EXPECT_EQ(cell.find(7, RuleType::FW_COMPOSE, 2, Punctuation::None), nullptr);
  EXPECT_THROW(cell.add(nullptr), grammar::ParseFailure);

  punctuated->used = true;
  cell.remove_unused();
  EXPECT_EQ(cell.values(), std::vector<ChartItem*>{punctuated});
  EXPECT_FALSE(cell.contains(other->category));
}

TEST(Chart, ParentsRememberHowPunctuationAndConjunctionWereBuilt) {
  World w({{"NN"}, {"NN"}}, "parents");
  Chart chart(w.sentence(), w.grammar);
  parser::Cell& cell = chart.new_cell(0, 1);
  ChartItem* left = chart.new_item(cell, 1, RuleType::FW_TYPERAISE, 0);
  ChartItem* right = chart.new_item(cell, 2, RuleType::BW_COMPOSE, 2);
  left->parses = 3;
  right->parses = 5;
  const auto parent = [&](RuleType type) {
    return chart.add_binary(cell, Rule::binary(9, 1, 2, type, 1, RuleDirection::Left), *left, *right);
  };
  const ChartItem* applied = parent(RuleType::FW_APPLY);
  EXPECT_TRUE(applied->same_class(9, RuleType::FW_APPLY, 1, Punctuation::None));
  EXPECT_EQ(applied->parses, 15);
  EXPECT_TRUE(parent(RuleType::FW_PUNCT)->same_class(9, RuleType::BW_COMPOSE, 2, Punctuation::FW));
  EXPECT_TRUE(parent(RuleType::BW_PUNCT)->same_class(9, RuleType::FW_TYPERAISE, 0, Punctuation::BW));
  EXPECT_TRUE(parent(RuleType::FW_CONJOIN)->same_class(9, RuleType::BW_COMPOSE, 2, Punctuation::None));
  // Coordinating a type-raised category stays type-raised.
  EXPECT_TRUE(parent(RuleType::BW_CONJOIN)->same_class(9, RuleType::FW_TYPERAISE, 0, Punctuation::None));
  // A second way of building the same item adds to it.
  EXPECT_EQ(parent(RuleType::FW_APPLY), applied);
  EXPECT_EQ(applied->children.size(), 2u);
  EXPECT_EQ(applied->parses, 30);
}

TEST(Chart, CompactionPreservesSharedChildrenAndScores) {
  config::Configuration configuration;
  data::Tagset tagset;
  data::WordTable words;
  grammar::Grammar grammar(configuration, tagset, words);
  data::Sentence sentence(configuration);
  sentence.add_word("1\tdog\t_\tNN\tNN\tX\t_", {configuration, tagset, words});
  Chart chart(sentence, grammar);
  chart.compact();
  EXPECT_FALSE(chart.success());

  parser::Cell& cell = chart.new_cell(0, 0);
  ChartItem* child = cell.add(chart.lexical_item(cell, Rule::unary(1, 2, RuleType::PRODUCTION)));
  chart.top = cell.add(chart.new_item(cell, 3, RuleType::TYPE_TOP, 0));
  chart.top->children.reserve(128);
  chart.top->children.push_back({Rule::unary(3, 1, RuleType::TYPE_TOP), child, nullptr, 7, 8, 9});
  chart.top->children.push_back(chart.top->children.front());
  child->alpha = -2.5;
  child->computed_probability = true;
  child->parents = 2;

  chart.compact();
  ASSERT_EQ(chart.top->children.size(), 2u);
  EXPECT_LT(chart.top->children.capacity(), 128u);
  const auto& first = chart.top->children.front();
  EXPECT_EQ(first.left, chart.top->children.back().left);
  EXPECT_EQ(first.left, chart.cell(0, 0)->find(1, RuleType::PRODUCTION, 0, Punctuation::None));
  EXPECT_EQ(first.right, nullptr);
  EXPECT_EQ(first.combinator, 8);
  EXPECT_EQ(first.left->alpha, -2.5);
  EXPECT_TRUE(first.left->computed_probability);
  EXPECT_EQ(first.left->parents, 2);
  EXPECT_EQ(first.left->children.front().left->type, RuleType::LEX);
}

TEST(Chart, AdjacentPunctuationIsNotBracketed) {
  World w({{"NN"}, {"."}, {"."}, {"VBD"}}, "punct");
  Chart chart(w.sentence(), w.grammar);
  EXPECT_TRUE(chart.punctuation_bracketing(0, 1));
  EXPECT_FALSE(chart.punctuation_bracketing(1, 2));
  EXPECT_TRUE(chart.punctuation_bracketing(2, 3));
  EXPECT_EQ(chart.tags().size(), 4u);
  EXPECT_EQ(chart.tags()[0], w.grammar.lex("NN"));
  // No word is known yet.
  EXPECT_EQ(chart.words()[0], w.words.lex("UNK:NN"));
}

TEST(Chart, EntitySpans) {
  World w({{"DT"}, {"NNP", "m.1"}, {"NNP", "m.1"}, {"VBD"}, {"NNP", "m.2"}}, "entity");
  Chart chart(w.sentence(), w.grammar);
  EXPECT_TRUE(chart.full_entity(1, 2));
  EXPECT_TRUE(chart.full_entity(4, 4));
  EXPECT_FALSE(chart.full_entity(1, 1));
  EXPECT_FALSE(chart.full_entity(0, 2));
  // Spans that cut an entity or end inside one.
  EXPECT_TRUE(chart.crossing_brackets(0, 1));
  EXPECT_TRUE(chart.crossing_brackets(2, 3));
  EXPECT_FALSE(chart.crossing_brackets(0, 0));
  EXPECT_FALSE(chart.crossing_brackets(0, 3));
  // As in the reference, a span that ends with a one word entity counts too.
  EXPECT_TRUE(chart.crossing_brackets(0, 4));
}

TEST(MaxProjectionPunctuation, PunctuatedChildrenMustBeArguments) {
  World w({{"NN"}, {"NN"}}, "projection");
  Chart chart(w.sentence(), w.grammar);
  parser::Cell& cell = chart.new_cell(0, 1);
  const auto item = [&](RuleType type, Punctuation punc) { return chart.new_item(cell, 1, type, 0, punc); };
  const auto rule = [](RuleType type, RuleDirection head) { return Rule::binary(3, 1, 2, type, 0, head); };
  const ChartItem* plain = item(RuleType::FW_APPLY, Punctuation::None);
  const ChartItem* fw = item(RuleType::FW_APPLY, Punctuation::FW);
  const ChartItem* bw = item(RuleType::FW_APPLY, Punctuation::BW);
  const ChartItem* raised = item(RuleType::FW_TYPERAISE, Punctuation::None);
  const ChartItem* raised_bw = item(RuleType::FW_TYPERAISE, Punctuation::BW);
  using parser::max_projection_punctuation;
  // Punctuation on the left goes on before punctuation on the right.
  EXPECT_TRUE(max_projection_punctuation(rule(RuleType::FW_PUNCT, RuleDirection::Right), *plain, *fw));
  EXPECT_FALSE(max_projection_punctuation(rule(RuleType::FW_PUNCT, RuleDirection::Right), *plain, *bw));
  EXPECT_TRUE(max_projection_punctuation(rule(RuleType::BW_PUNCT, RuleDirection::Left), *fw, *plain));
  EXPECT_TRUE(max_projection_punctuation(rule(RuleType::FW_APPLY, RuleDirection::Left), *plain, *plain));
  // X/Y Y: only the argument Y may carry punctuation ...
  EXPECT_TRUE(max_projection_punctuation(rule(RuleType::FW_APPLY, RuleDirection::Left), *plain, *bw));
  EXPECT_FALSE(max_projection_punctuation(rule(RuleType::FW_APPLY, RuleDirection::Left), *bw, *plain));
  // ... and a type-raised functor is really the argument.
  EXPECT_TRUE(max_projection_punctuation(rule(RuleType::FW_APPLY, RuleDirection::Left), *raised_bw, *plain));
  EXPECT_FALSE(max_projection_punctuation(rule(RuleType::FW_APPLY, RuleDirection::Left), *raised, *bw));
  EXPECT_TRUE(max_projection_punctuation(rule(RuleType::BW_APPLY, RuleDirection::Right), *bw, *plain));
}

TEST(InductionParser, BuildsAConsistentForestAndTeachesTheGrammar) {
  World w({{"DT"}, {"NN"}, {"VBD"}, {"DT"}, {"JJ"}, {"NN"}, {"."}}, "forest");
  w.induce(2);
  w.configuration.complex_args = true;
  const parser::Charts charts = parser::parse_corpus(w.configuration, w.grammar, *w.corpus, Action::B1);
  EXPECT_FALSE(w.configuration.complex_args);
  EXPECT_FALSE(w.grammar.first_prepare);
  ASSERT_EQ(charts.size(), 1u);
  const Chart& chart = *charts.front();
  ASSERT_TRUE(chart.success());
  EXPECT_EQ(chart.id(), 0);
  EXPECT_EQ(chart.length(), 7);
  EXPECT_GT(chart.parses, 1);
  EXPECT_EQ(chart.parses, chart.top->parses);
  EXPECT_TRUE(chart.top->same_class(w.grammar.top, RuleType::TYPE_TOP, 0, Punctuation::None));
  EXPECT_EQ(chart.cell(0, 6)->find(w.grammar.top, RuleType::TYPE_TOP, 0, Punctuation::None), chart.top);

  // What is left in the cells is what TOP reaches (the leaves are in no cell).
  const std::set<const ChartItem*> forest = reachable(chart);
  std::size_t in_cells = 0;
  std::size_t leaves = 0;
  for (int i = 0; i < chart.length(); ++i) {
    for (int j = i; j < chart.length(); ++j) {
      for (const ChartItem* item : chart.cell(i, j)->values()) {
        ++in_cells;
        EXPECT_TRUE(forest.contains(item));
        EXPECT_TRUE(item->used);
        EXPECT_EQ(item->x, i);
        EXPECT_EQ(item->y, j);
      }
    }
  }
  for (const ChartItem* item : forest) {
    if (item->children.empty()) {
      ++leaves;
      EXPECT_EQ(item->type, RuleType::LEX);
      EXPECT_EQ(item->x, item->y);
      continue;
    }
    // Derivations below an item: over all ways of building it; around it:
    // inside times outside is the same everywhere along a cut of the forest.
    double parses = 0;
    for (const parser::BackPointer& bp : item->children) {
      EXPECT_TRUE(w.grammar.required_rules.contains(bp.rule));
      EXPECT_EQ(bp.rule.a, item->category);
      EXPECT_EQ(bp.rule.b, bp.left->category);
      if (bp.is_unary()) {
        EXPECT_EQ(w.grammar.unary_check(bp.rule.a, bp.rule.b), Valid::Valid);
        EXPECT_EQ(bp.left->x, item->x);
        EXPECT_EQ(bp.left->y, item->y);
        parses += bp.left->children.empty() ? 1 : bp.left->parses;
      } else {
        EXPECT_EQ(w.grammar.combination(bp.rule.b, bp.rule.c), Valid::Valid);
        EXPECT_EQ(bp.left->x, item->x);
        EXPECT_EQ(bp.left->y + 1, bp.right->x);
        EXPECT_EQ(bp.right->y, item->y);
        parses += bp.left->parses * bp.right->parses;
      }
    }
    EXPECT_EQ(item->parses, parses);
  }
  EXPECT_EQ(in_cells + leaves, forest.size());
  EXPECT_EQ(chart.top->outside_parses, 1);
  // Every derivation has exactly one item over the first word.
  double through_first_word = 0;
  for (const ChartItem* item : chart.cell(0, 0)->values()) {
    // An item under a unary rule is counted with its parent.
    bool has_unary_parent = false;
    for (const ChartItem* parent : chart.cell(0, 0)->values()) {
      for (const parser::BackPointer& bp : parent->children) {
        has_unary_parent = has_unary_parent || bp.left == item;
      }
    }
    if (!has_unary_parent) {
      through_first_word += item->parses * item->outside_parses;
    }
  }
  EXPECT_EQ(through_first_word, chart.parses);

  // Testing uses the rules that training kept: it finds the same parses.
  Chart again(w.sentence(), w.grammar);
  parser::InductionParser tester(w.grammar, Action::Test);
  EXPECT_TRUE(tester.test());
  tester.parse(again);
  ASSERT_TRUE(again.success());
  EXPECT_EQ(again.parses, chart.parses);
}

TEST(InductionParser, ASentenceWithoutParseLeavesNoForest) {
  World w({{"DT"}, {"NN"}, {"VBD"}}, "failure");
  w.induce(1);
  // Nothing was learnt from parsing, so nothing may be used for testing.
  Chart chart(w.sentence(), w.grammar);
  parser::InductionParser tester(w.grammar, Action::Test);
  tester.parse(chart);
  EXPECT_FALSE(chart.success());
  EXPECT_EQ(chart.parses, 0);
  EXPECT_TRUE(chart.has_cells());
  parser::ContextBuilder contexts(w.grammar, true);
  chart.clean_forest(true, contexts);
  EXPECT_FALSE(chart.has_cells());
  EXPECT_EQ(chart.cell(0, 0), nullptr);
  EXPECT_TRUE(w.grammar.required_rules.empty());
}

TEST(InductionParser, MorePowerfulActionsFindMoreParses) {
  double previous = 0;
  for (const Action action : {Action::B0, Action::B1}) {
    World w({{"DT"}, {"NN"}, {"VBD"}, {"RB"}, {"IN"}, {"DT"}, {"NN"}}, "power");
    w.induce(2);
    const parser::Charts charts = parser::parse_corpus(w.configuration, w.grammar, *w.corpus, action);
    ASSERT_EQ(charts.size(), 1u);
    EXPECT_GE(charts.front()->parses, previous);
    previous = charts.front()->parses;
  }
  EXPECT_GT(previous, 0);
}

}  // namespace
