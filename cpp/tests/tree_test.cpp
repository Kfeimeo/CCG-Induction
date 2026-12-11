#include <gtest/gtest.h>

#include <algorithm>
#include <map>
#include <string>
#include <tuple>
#include <vector>

#include <nlohmann/json.hpp>

#include "ccgi/data/auto_format.hpp"
#include "ccgi/grammar/grammar.hpp"
#include "ccgi/parser/chart.hpp"
#include "ccgi/parser/dependencies.hpp"
#include "ccgi/parser/induction_parser.hpp"
#include "ccgi/parser/tree.hpp"
#include "golden.hpp"

namespace {

using namespace ccgi;
using config::CoNLLDependency;
using nlohmann::json;
using parser::Tree;

// The setting of the Java tests of trees and dependencies.
struct World {
  config::Configuration configuration =
      config::Configuration::from_file(test::repo_root() / "golden" / "configs" / "sample.properties");
  data::Tagset tagset;
  data::WordTable words;
  grammar::Grammar grammar{configuration, tagset, words};
  World() { tagset.read_tag_mapping(test::repo_root() / "src/main/resources/english.pos.map"); }
  data::ReadContext context() { return {configuration, tagset, words, &grammar}; }
};

std::string rule_key(const grammar::Rule& rule, const grammar::Grammar& g) {
  std::string key = std::string(grammar::to_string(rule.type)) + " " + g.pretty(rule.a) + " -> " + g.pretty(rule.b);
  if (rule.is_binary()) {
    key += " " + g.pretty(rule.c) + " " + std::to_string(rule.arity) + " " + std::string(grammar::to_string(rule.head));
  }
  return key;
}

void nodes(const Tree& tree, const grammar::Grammar& g, json& out) {
  json node = {{"x", tree.x},
               {"y", tree.y},
               {"cat", g.pretty(tree.category)},
               {"type", grammar::to_string(tree.type)},
               {"arity", tree.arity},
               {"head", tree.head_index},
               {"rule", nullptr}};
  if (tree.rule) {
    node["rule"] = rule_key(*tree.rule, g);
  }
  out.push_back(std::move(node));
  if (tree.left) {
    nodes(*tree.left, g, out);
  }
  if (tree.right) {
    nodes(*tree.right, g, out);
  }
}

std::string pad4(int value) {
  const std::string digits = std::to_string(value);
  return digits.size() < 4 ? std::string(4 - digits.size(), '0') + digits : digits;
}

// The forest in the layout of the reference: items by key, the equal leaves
// of a token as one, sorted back pointers.
json forest(const parser::Chart& chart, const grammar::Grammar& g) {
  const auto key = [&](const parser::ChartItem* item) {
    return pad4(item->y - item->x) + "|" + pad4(item->x) + "|" + pad4(item->y) + "|" + g.pretty(item->category) +
           "|" + std::string(grammar::to_string(item->type)) + "|" + std::to_string(item->arity) + "|" +
           std::string(parser::to_string(item->punc));
  };
  std::map<std::string, const parser::ChartItem*> unique;
  std::vector<const parser::ChartItem*> stack{chart.top};
  while (!stack.empty()) {
    const parser::ChartItem* item = stack.back();
    stack.pop_back();
    if (!unique.emplace(key(item), item).second) {
      continue;
    }
    for (const parser::BackPointer& bp : item->children) {
      stack.push_back(bp.left);
      if (bp.right != nullptr) {
        stack.push_back(bp.right);
      }
    }
  }
  std::map<std::string, int> index;
  for (const auto& entry : unique) {
    const int next = static_cast<int>(index.size());
    index.emplace(entry.first, next);
  }
  json items = json::array();
  for (const auto& [item_key, item] : unique) {
    std::vector<std::tuple<std::string, int, int>> bps;
    for (const parser::BackPointer& bp : item->children) {
      bps.emplace_back(rule_key(bp.rule, g), index.at(key(bp.left)), bp.right ? index.at(key(bp.right)) : -1);
    }
    std::sort(bps.begin(), bps.end());
    json pointers = json::array();
    for (const auto& [rule, left, right] : bps) {
      json pointer = {{"rule", rule}, {"l", left}};
      if (right >= 0) {
        pointer["r"] = right;
      }
      pointers.push_back(std::move(pointer));
    }
    items.push_back({{"x", item->x},
                     {"y", item->y},
                     {"cat", g.pretty(item->category)},
                     {"type", grammar::to_string(item->type)},
                     {"arity", item->arity},
                     {"punc", parser::to_string(item->punc)},
                     {"bps", std::move(pointers)}});
  }
  return {{"id", 0},
          {"tags", chart.sentence().as_tags(g.tagset())},
          {"words", chart.sentence().to_string(g.words(), g.tagset())},
          {"parses", chart.parses},
          {"top", index.at(key(chart.top))},
          {"items", std::move(items)}};
}

const std::map<std::string, CoNLLDependency> kStyles{{"X1_CC___X1_X2", CoNLLDependency::X1_CC___X1_X2},
                                                     {"X1_CC___CC_X2", CoNLLDependency::X1_CC___CC_X2},
                                                     {"X1_X2___X2_CC", CoNLLDependency::X1_X2___X2_CC},
                                                     {"X2_X1___X2_CC", CoNLLDependency::X2_X1___X2_CC},
                                                     {"CC_X1___CC_X2", CoNLLDependency::CC_X1___CC_X2}};
// The order in which the reference went through the conventions.
const char* const kStyleOrder[] = {"X1_CC___X1_X2", "X1_CC___CC_X2", "X1_X2___X2_CC", "X2_X1___X2_CC",
                                   "CC_X1___CC_X2"};

// Every derivation of the reference (those of the Java tests and parses of
// the golden experiments) is read into one grammar, as there: same tree,
// same CCG and CoNLL dependencies, same chart.
TEST(GoldenTrees, DerivationsDependenciesAndChartsMatchJava) {
  World w;
  parser::InductionParser parser(w.grammar, config::Action::Supervised);
  int count = 0;
  for (const json& record : test::read_jsonl(test::golden_dir() / "static" / "trees.jsonl.gz")) {
    const std::string derivation = record.at("auto");
    SCOPED_TRACE(derivation);
    ASSERT_EQ(record.at("status"), "ok");
    data::Sentence sentence = data::sentence_from_auto(derivation, w.context());
    sentence.create_json(w.words, w.tagset);
    EXPECT_EQ(sentence.as_tags(w.tagset), record.at("tags").get<std::string>());
    EXPECT_EQ(sentence.to_string(w.words, w.tagset), record.at("words").get<std::string>());

    const std::unique_ptr<Tree> tree = parser::tree_from_auto(derivation, w.grammar);
    EXPECT_EQ(tree->to_string(w.grammar), record.at("tree").get<std::string>());
    json tree_nodes = json::array();
    nodes(*tree, w.grammar, tree_nodes);
    EXPECT_EQ(tree_nodes, record.at("nodes"));

    parser::feature_structure(*tree, ccg::DepType::CCG, w.grammar);
    EXPECT_EQ(sentence.json->parg_string(parser::ccg_dependencies(*tree, sentence, w.grammar)),
              record.at("parg").get<std::string>());

    for (const char* style : kStyleOrder) {
      w.configuration.conll_dependencies = kStyles.at(style);
      const std::unique_ptr<Tree> fresh = parser::tree_from_auto(derivation, w.grammar);
      parser::feature_structure(*fresh, ccg::DepType::CoNLL, w.grammar);
      EXPECT_EQ(sentence.json->conll_string(parser::conll_dependencies(*fresh, sentence, w.grammar)),
                record.at("conll").at(style).get<std::string>())
          << style;
    }

    parser::Chart chart(sentence, w.grammar);
    parser.parse(chart);
    ASSERT_TRUE(chart.success());
    EXPECT_EQ(forest(chart, w.grammar), record.at("forest"));
    ++count;
    if (testing::Test::HasFailure()) {
      break;  // later derivations depend on what this one left in the grammar
    }
  }
  EXPECT_EQ(count, 279);
}

TEST(AutoFormat, LeafFields) {
  const std::string derivation =
      "(<T S 1 2> (<L N PRP PRP I NP>) (<T S\\N 0 2> (<L (S\\.N)/.N VBD VBD saw (S\\N_1)/N_2>) (<L N NNP NNP Kim N>)))";
  EXPECT_EQ(data::auto_to_cats(derivation), (std::vector<std::string>{"N", "(S\\N)/N", "N"}));
  EXPECT_EQ(data::auto_to_tags(derivation, config::AutoType::CCGBANK),
            (std::vector<std::string>{"PRP", "VBD", "NNP"}));
  EXPECT_EQ(data::auto_to_words(derivation, config::AutoType::CCGBANK),
            (std::vector<std::string>{"I", "saw", "Kim"}));
  // C&C writes the word before the tags.
  EXPECT_EQ(data::auto_to_words("(<L N Kim NNP NNP N>)", config::AutoType::CANDC), (std::vector<std::string>{"Kim"}));
  EXPECT_EQ(data::auto_to_tags("(<L N Kim Kim NNP N>)", config::AutoType::CANDC), (std::vector<std::string>{"NNP"}));

  World w;
  const data::Sentence sentence = data::sentence_from_auto(derivation, w.context());
  EXPECT_EQ(sentence.length(), 3);
  EXPECT_TRUE(sentence.is_statement());
  EXPECT_EQ(sentence.auto_parse, derivation);
  // Each token is restricted to its category in the derivation.
  ASSERT_TRUE(sentence.get(1).categories().has_value());
  EXPECT_EQ(w.grammar.pretty(sentence.get(1).categories()->front()), "(S\\N)/N");
}

TEST(Tree, ReadsSpansHeadsAndRules) {
  World w;
  const std::unique_ptr<Tree> tree = parser::tree_from_auto(
      "(<T S 1 2> (<L N PRP PRP I NP>) (<T S\\N 0 2> (<L (S\\N)/N VBD VBD saw X>) (<L N NNP NNP Kim N>)))", w.grammar);
  EXPECT_EQ(tree->x, 0);
  EXPECT_EQ(tree->y, 2);
  EXPECT_EQ(tree->type, grammar::RuleType::BW_APPLY);
  EXPECT_EQ(tree->head_index, 1);
  ASSERT_TRUE(tree->right && tree->right->left && tree->right->right);
  EXPECT_EQ(tree->right->type, grammar::RuleType::FW_APPLY);
  EXPECT_EQ(tree->right->x, 1);
  // A lexical category sits on a leaf that holds the tag.
  const Tree& verb = *tree->right->left;
  EXPECT_EQ(verb.type, grammar::RuleType::PRODUCTION);
  ASSERT_TRUE(verb.left);
  EXPECT_EQ(verb.left->type, grammar::RuleType::LEX);
  EXPECT_EQ(w.grammar.pretty(verb.left->category), "VBD");
  EXPECT_FALSE(verb.left->rule.has_value());
  // The rules of the derivation are in the grammar now.
  EXPECT_TRUE(w.grammar.rules(tree->left->category, tree->right->category).contains(*tree->rule));

  // Two derivations in one line are not a tree.
  EXPECT_THROW(static_cast<void>(parser::tree_from_auto("(<L N NN NN a N>) (<L N NN NN b N>)", w.grammar)),
               grammar::ParseFailure);
}

TEST(Sentences, ReadsAutoCorpora) {
  World w;
  const auto file = std::filesystem::temp_directory_path() / "ccgi_tree_test.auto";
  {
    io::TextWriter writer(file);
    writer.write("ID=wsj_0001.1 PARSER=GOLD NUMPARSE=1\n"
                 "(<T S 1 2> (<L N PRP PRP I NP>) (<L S\\N VBD VBD slept X>))\n"
                 "ID=wsj_0001.2 PARSER=GOLD NUMPARSE=1\n"
                 "(<T S 1 2> (<L N NNP NNP Kim NP>) (<T S\\N 0 2> (<L (S\\N)/N VBD VBD saw X>) (<L N PRP PRP me N>)))\n");
    writer.close();
  }
  data::Sentences corpus(w.context(), 1, 20, {file.string()});
  const data::Sentence* first = corpus.next();
  ASSERT_NE(first, nullptr);
  EXPECT_EQ(first->length(), 2);
  EXPECT_TRUE(first->auto_parse.has_value());
  const data::Sentence* second = corpus.next();
  ASSERT_NE(second, nullptr);
  EXPECT_EQ(second->length(), 3);
  EXPECT_EQ(second->id, 1);
  EXPECT_EQ(corpus.next(), nullptr);
  std::filesystem::remove(file);

  // A supervised parse turns each derivation into its chart.
  const parser::Charts charts =
      parser::parse_corpus(w.configuration, w.grammar, corpus, config::Action::Supervised);
  ASSERT_EQ(charts.size(), 2u);
  EXPECT_EQ(charts[1]->parses, 1);
  EXPECT_EQ(charts[1]->cell(0, 2)->values().size(), 2u);  // S and TOP
}

}  // namespace
