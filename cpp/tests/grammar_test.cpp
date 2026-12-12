#include <gtest/gtest.h>

#include <filesystem>
#include <fstream>
#include <map>
#include <string>
#include <vector>

#include "ccgi/grammar/combinator.hpp"
#include "ccgi/grammar/grammar.hpp"
#include "ccgi/grammar/induction.hpp"
#include "golden.hpp"

namespace {

using namespace ccgi;
using ccg::Category;
using config::Action;
using config::Configuration;
using grammar::CategorySet;
using grammar::Grammar;
using grammar::Rule;
using grammar::RuleType;
using grammar::Valid;

const Category N(ccg::atom::N);
const Category S(ccg::atom::S);

Category modifier(Category cat) {
  cat.modifier = true;
  return cat;
}

// A grammar over the English tag set, as an induction experiment starts.
struct World {
  Configuration configuration;
  data::Tagset tagset;
  data::WordTable words;
  Grammar grammar{configuration, tagset, words};
  World() { tagset.read_tag_mapping(test::repo_root() / "src/main/resources/english.pos.map"); }
  data::ReadContext context() { return {configuration, tagset, words, &grammar}; }
};

// ------------------------------------------------------------- vs. Java

const std::map<std::string, Action> kActions{
    {"B0", Action::B0},       {"B1", Action::B1},       {"B1Mod", Action::B1Mod},
    {"B1ModTR", Action::B1ModTR}, {"B2", Action::B2},   {"B2Mod", Action::B2Mod},
    {"B2ModTR", Action::B2ModTR}, {"B3Mod_B2TR_B0Else", Action::B3Mod_B2TR_B0Else}};

class GoldenGrammar : public testing::TestWithParam<const char*> {};

// Every category of the final Java grammar is read back with the same
// properties and id, and every ordered pair of them combines the same way
// under each parse action: same rule type, parent, arity and head.
TEST_P(GoldenGrammar, CategoriesAndCombinationsMatchJava) {
  const std::string name = GetParam();
  Configuration c = Configuration::from_file(test::repo_root() / "golden" / "configs" / (name + ".properties"));
  data::Tagset tagset;
  tagset.read_tag_mapping(test::repo_root() / *c.tagset);
  data::WordTable words;
  Grammar base(c, tagset, words);
  std::vector<std::string> files;
  for (const std::string& file : c.train_files) {
    files.push_back((test::repo_root() / file).string());
  }
  // Reading the corpus and initialising create the punctuation atoms, which fixes the ids.
  data::Sentences corpus({c, tagset, words, &base}, c.shortest_sentence, c.longest_sentence, files);
  corpus.load_into_memory();
  base.init();

  std::map<std::string, Category> categories;
  int unreadable = 0;
  for (const auto& record : test::read_jsonl(test::golden_dir() / name / "categories.jsonl.gz")) {
    const std::string text = record.at("cat");
    if (!record.at("readable").get<bool>()) {
      ++unreadable;
      EXPECT_THROW(static_cast<void>(base.parse(text)), ccg::CategoryError) << text;
      continue;
    }
    const auto parsed = base.parse(text);
    ASSERT_TRUE(parsed) << text;
    Category cat = *parsed;
    EXPECT_EQ(base.to_string(cat), record.at("reparsed").get<std::string>()) << text;
    ASSERT_TRUE(record.at("reparsedEqual").get<bool>()) << text;
    EXPECT_EQ(std::to_string(cat.id()), record.at("id").get<std::string>()) << text;
    EXPECT_EQ(ccg::is_atomic(cat), record.at("atomic").get<bool>()) << text;
    EXPECT_EQ(cat.arity(), record.at("arity").get<int>()) << text;
    EXPECT_EQ(cat.modifier, record.at("modifier").get<bool>()) << text;
    EXPECT_EQ(cat.has_conj, record.at("hasConj").get<bool>()) << text;
    EXPECT_EQ(cat.depth(), record.at("depth").get<int>()) << text;
    EXPECT_EQ(cat.number_of_arguments(), record.at("numberOfArguments").get<int>()) << text;
    EXPECT_EQ(cat.number_of_nominal_arguments(), record.at("numberOfNomArguments").get<int>()) << text;
    EXPECT_EQ(ccg::to_string(cat.direction()), record.at("direction").get<std::string>()) << text;
    if (cat.is_complex()) {
      EXPECT_EQ(base.to_string(cat.result()), record.at("result").get<std::string>()) << text;
      EXPECT_EQ(base.to_string(cat.argument()), record.at("argument").get<std::string>()) << text;
    } else {
      EXPECT_TRUE(record.at("result").is_null()) << text;
    }
    // The grammar remembers how a category was first built: the result of a generalised
    // composition of arity n wraps the result of one of arity n-1, and application hands
    // that inner category on as it is.
    const int composed = record.at("compositionArity").get<int>();
    if (composed > 1 && cat.is_complex()) {
      Category inner = cat.result();
      inner.composition_arity = composed - 1;
      Category rebuilt = Category::complex(inner, cat.argument(), cat.direction());
      rebuilt.modifier = cat.modifier;
      rebuilt.has_conj = cat.has_conj;
      ASSERT_EQ(rebuilt, cat) << text;
      cat = rebuilt;
    }
    cat.composition_arity = composed;
    base.nt(cat);
    ASSERT_TRUE(categories.emplace(text, cat).second) << text;
  }
  EXPECT_LE(unreadable, 1);

  const auto records = test::read_jsonl(test::golden_dir() / name / "combine.jsonl.gz");
  std::vector<std::string> order;  // the order in which the reference visits the categories
  for (const auto& record : records) {
    if (record.at("action") != records.front().at("action")) {
      break;
    }
    order.push_back(record.at("left"));
  }
  ASSERT_EQ(order.size(), categories.size() + static_cast<std::size_t>(unreadable));
  ASSERT_EQ(records.size(), order.size() * kActions.size());

  int rules = 0;
  int failures = 0;
  std::size_t index = 0;
  for (std::size_t block = 0; block < kActions.size(); ++block) {
    const Action action = kActions.at(records[index].at("action").get<std::string>());
    Grammar grammar = base;  // each action starts from the same grammar
    for (const std::string& left_name : order) {
      const auto& record = records[index++];
      ASSERT_EQ(record.at("left").get<std::string>(), left_name);
      const auto& results = record.at("results");
      std::size_t next = 0;
      const auto left = categories.find(left_name);
      for (const std::string& right_name : order) {
        const nlohmann::json* expected = nullptr;
        if (next < results.size() && results[next].at("right") == right_name) {
          expected = &results[next++];
        }
        const auto right = categories.find(right_name);
        if (left == categories.end() || right == categories.end()) {
          continue;  // the one category Java prints but cannot read
        }
        const std::string where =
            std::string(config::to_string(action)) + ": " + left_name + "   " + right_name;
        std::optional<Rule> rule;
        bool failed = false;
        try {
          rule = grammar::induce_rule(grammar, action, left->second, right->second);
        } catch (const grammar::ParseFailure&) {
          failed = true;
        }
        if (expected == nullptr) {
          EXPECT_FALSE(rule || failed) << where;
          continue;
        }
        if (expected->at("type") == "FAILED") {
          EXPECT_TRUE(failed) << where;
          ++failures;
          continue;
        }
        ASSERT_TRUE(rule) << where;
        ++rules;
        EXPECT_EQ(grammar::to_string(rule->type), expected->at("type").get<std::string>()) << where;
        EXPECT_EQ(grammar.pretty(rule->a), expected->at("parent").get<std::string>()) << where;
        EXPECT_EQ(std::to_string(rule->a), expected->at("parentId").get<std::string>()) << where;
        EXPECT_EQ(rule->arity, expected->at("arity").get<int>()) << where;
        EXPECT_EQ(grammar::to_string(rule->head), expected->at("head").get<std::string>()) << where;
        EXPECT_EQ(rule->b, left->second.id()) << where;
        EXPECT_EQ(rule->c, right->second.id()) << where;
        EXPECT_NE(grammar.combination(rule->b, rule->c), Valid::Unknown) << where;
        // The same triple read as a treebank production.
        std::string supervised;
        try {
          const Category parent = grammar.category(rule->a);
          const Rule again = grammar::create_supervised_rule(grammar, parent, left->second, right->second);
          supervised = std::string(grammar::to_string(again.type)) + " " + std::to_string(again.arity) + " " +
                       std::string(grammar::to_string(again.head));
        } catch (const grammar::ParseFailure&) {
          supervised = "FAILED";
        }
        EXPECT_EQ(supervised, expected->at("supervised").get<std::string>()) << where;
      }
      EXPECT_EQ(next, results.size()) << left_name;
    }
  }
  EXPECT_GT(rules, 20000);
  EXPECT_GT(failures, 0);
}

INSTANTIATE_TEST_SUITE_P(Sets, GoldenGrammar, testing::Values("sample", "tinystories60"));

// ------------------------------------------------------------- Grammar

TEST(Grammar, SymbolsAndConflicts) {
  World w;
  Grammar& g = w.grammar;
  const std::int64_t n = g.nt(N);
  EXPECT_EQ(n, 93);
  EXPECT_EQ(g.nt(N), n);
  EXPECT_EQ(g.category(n), N);
  EXPECT_EQ(g.pretty(n), "N");
  const std::int64_t word = g.lex("dog");
  EXPECT_EQ(g.pretty(word), "dog");
  EXPECT_EQ(g.pretty(12345), "null");
  EXPECT_EQ(g.find_category(12345), nullptr);
  EXPECT_THROW(static_cast<void>(g.category(12345)), grammar::GrammarError);
  const Category transitive = S.backward(N).forward(N);
  g.nt_recursively(transitive);
  EXPECT_NE(g.find_category(S.backward(N).id()), nullptr);
  EXPECT_NE(g.find_category(S.id()), nullptr);
  EXPECT_EQ(g.categories().size(), 4u);
  EXPECT_EQ(g.parse("(S\\N)/N"), transitive);
}

TEST(Grammar, InitSeedsTheLexiconFromTagClasses) {
  World w;
  Grammar& g = w.grammar;
  EXPECT_FALSE(g.initialized);
  g.init();
  EXPECT_TRUE(g.initialized);
  EXPECT_EQ(g.pretty(g.top), "TOP");
  EXPECT_EQ(g.pretty(g.s_nt), "S");
  const auto has = [&](const char* tag, const Category& cat) {
    return g.rules(g.lex(tag)).contains(Rule::unary(cat.id(), g.lex(tag), RuleType::PRODUCTION));
  };
  EXPECT_TRUE(has("NN", N));
  EXPECT_TRUE(has("VBD", S));
  EXPECT_FALSE(has("VBD", N));
  EXPECT_TRUE(has("CC", Category(ccg::atom::conj)));
  EXPECT_TRUE(has(".", Category(*g.atoms().find("."))));
  EXPECT_TRUE(g.atoms().is_punctuation(*g.atoms().find("?")));
  // TOP rewrites to S, N, S/N and S\N
  for (const Category& root : {S, N, S.forward(N), S.backward(N)}) {
    EXPECT_TRUE(g.rules(root.id()).contains(Rule::unary(g.top, root.id(), RuleType::TYPE_TOP)));
    EXPECT_EQ(g.unary_check(g.top, root.id()), Valid::Unused);
  }
  // ... but not to other atoms
  EXPECT_FALSE(g.create_rule(g.top, g.nt(Category(ccg::atom::PP)), RuleType::TYPE_TOP));
  EXPECT_EQ(g.unary_check(g.top, 4711), Valid::Unknown);
  EXPECT_EQ(g.lex_cats().size(), w.tagset.tags().size());
}

TEST(Grammar, EnglishPhraseSeeds) {
  World w;
  w.configuration.set("englishPhraseSeeds", "true");  // the old name of both seed switches
  w.grammar.init();
  Grammar& g = w.grammar;
  const Category np(ccg::atom::NP);
  EXPECT_TRUE(g.rules(g.lex("DT")).contains(Rule::unary(np.forward(N).id(), g.lex("DT"), RuleType::PRODUCTION)));
  EXPECT_TRUE(g.rules(g.lex("PRP")).contains(Rule::unary(np.id(), g.lex("PRP"), RuleType::PRODUCTION)));
  // TOP rewrites to S|NP, but, as in the Java code, not to the atom NP itself.
  EXPECT_FALSE(g.rules(np.id()).contains(Rule::unary(g.top, np.id(), RuleType::TYPE_TOP)));
  const std::int64_t s_b_np = S.backward(np).id();
  EXPECT_TRUE(g.rules(s_b_np).contains(Rule::unary(g.top, s_b_np, RuleType::TYPE_TOP)));
}

TEST(Grammar, UnaryRules) {
  World w;
  Grammar& g = w.grammar;
  const std::int64_t n = g.nt(N);
  const std::int64_t tag = g.lex("NN");
  EXPECT_FALSE(g.get_rule(n, tag, RuleType::PRODUCTION, false));
  const auto created = g.get_rule(n, tag, RuleType::PRODUCTION, true);
  ASSERT_TRUE(created);
  EXPECT_EQ(g.get_rule(n, tag, RuleType::PRODUCTION, false), created);
  g.set_unary_check(n, tag, Valid::Valid);
  g.create_rule(n, tag, RuleType::PRODUCTION);  // keeps what is known
  EXPECT_EQ(g.unary_check(n, tag), Valid::Valid);
  g.create_supervised_rule(n, tag, RuleType::PRODUCTION);  // resets it
  EXPECT_EQ(g.unary_check(n, tag), Valid::Unused);
  EXPECT_EQ(g.rule_to_string(*created), "#UNARY#  PRODUCTION      N                    -> NN                  ");
  EXPECT_TRUE(g.rules(4711).empty());
}

TEST(Grammar, BinaryRuleHeadsAndModifiers) {
  World w;
  Grammar& g = w.grammar;
  const Category n_n = modifier(N.forward(N));
  const Category s_b_n = S.backward(N);
  // A modifier is never the head, and its result keeps the modified category.
  Rule rule = g.create_rule(N, n_n, N, RuleType::FW_APPLY, 0);
  EXPECT_EQ(rule.head, grammar::RuleDirection::Right);
  // A functor is the head.
  rule = g.create_rule(s_b_n, s_b_n.forward(N), N, RuleType::FW_APPLY, 0);
  EXPECT_EQ(rule.head, grammar::RuleDirection::Left);
  EXPECT_EQ(g.rule_to_string(rule),
            "#BINARY#  FW_APPLY        S\\N                  -> (S\\N)/N              N                    0     Left ");
  // Auxiliaries, (S\N)/(S\N), behave like modifiers.
  rule = g.create_rule(s_b_n, s_b_n.forward(s_b_n), s_b_n, RuleType::FW_APPLY, 0);
  EXPECT_EQ(rule.head, grammar::RuleDirection::Right);
  rule = g.create_rule(S, N, s_b_n, RuleType::BW_APPLY, 0);
  EXPECT_EQ(rule.head, grammar::RuleDirection::Right);
  // Composing two modifiers gives a modifier.
  rule = g.create_rule(N.forward(N), n_n, n_n, RuleType::FW_COMPOSE, 1);
  EXPECT_TRUE(g.category(rule.a).modifier);
  EXPECT_EQ(g.rules(n_n.id(), n_n.id()).size(), 1u);
  EXPECT_THROW(g.create_rule(N, N, N, RuleType::PRODUCTION, 0), grammar::ParseFailure);
}

TEST(Grammar, IncorporateNewRules) {
  World w;
  Grammar& g = w.grammar;
  g.init();
  EXPECT_THROW(g.incorporate_new_rules(), grammar::GrammarError);  // nothing was induced
  const data::Pos vb = w.tagset.intern("VB");
  const Category s_b_n = S.backward(N);
  const Category too_big = s_b_n.forward(N).forward(N).forward(N);
  g.new_lex_cats()[vb] = {s_b_n, S.forward(N), too_big};
  g.incorporate_new_rules();
  EXPECT_TRUE(g.new_lex_cats()[vb].empty());
  EXPECT_EQ(g.lex_cats()[vb], (CategorySet{s_b_n, S.forward(N)}));
  EXPECT_TRUE(g.get_rule(s_b_n.id(), g.lex("VB"), RuleType::PRODUCTION, false));
  // Both S\N and S/N are lexical: N may be type-raised over them.
  const std::int64_t n = N.id();
  EXPECT_TRUE(g.rules(n).contains(Rule::unary(S.forward(s_b_n).id(), n, RuleType::FW_TYPERAISE)));
  EXPECT_TRUE(g.rules(n).contains(Rule::unary(S.backward(S.forward(N)).id(), n, RuleType::BW_TYPERAISE)));
}

TEST(Grammar, CopyAndMerge) {
  World w;
  Grammar& g = w.grammar;
  g.init();
  Grammar local = g;
  const Category s_b_n = S.backward(N);
  const Rule rule = local.create_rule(S, N, s_b_n, RuleType::BW_APPLY, 0);
  local.add_combination(rule, Valid::Valid);
  local.required_rules.insert(rule);
  local.new_lex_cats()[w.tagset.intern("VB")].insert(s_b_n);
  local.set_unary_check(g.top, g.s_nt, Valid::Valid);
  EXPECT_EQ(g.combination(rule.b, rule.c), Valid::Unknown);
  EXPECT_TRUE(g.rules(rule.b, rule.c).empty());
  g.set_combination(rule.b, rule.c, Valid::Unused);
  g.merge(local);
  EXPECT_EQ(g.combination(rule.b, rule.c), Valid::Valid);
  EXPECT_EQ(g.unary_check(g.top, g.s_nt), Valid::Valid);
  EXPECT_TRUE(g.rules(rule.b, rule.c).contains(rule));
  EXPECT_TRUE(g.required_rules.contains(rule));
  EXPECT_TRUE(g.new_lex_cats()[w.tagset.intern("VB")].contains(s_b_n));
  // Atom names are shared between the copies.
  EXPECT_EQ(&g.atoms(), &local.atoms());
}

TEST(Grammar, PrintsRules) {
  World w;
  const auto folder = std::filesystem::temp_directory_path() / "ccgi_grammar_test_print";
  std::filesystem::create_directories(folder);
  w.configuration.folder = folder.string();
  w.configuration.print_models_verbose = false;
  w.grammar.init();
  w.grammar.print("Grammar.gz");
  EXPECT_FALSE(std::filesystem::exists(folder / "Grammar.gz"));  // only in verbose mode
  w.configuration.print_models_verbose = true;
  w.grammar.required_rules.insert(Rule::unary(w.grammar.top, w.grammar.s_nt, RuleType::TYPE_TOP));
  w.grammar.print("Grammar.gz");
  int required = 0;
  const auto lines = io::read_lines(folder / "Grammar.gz");
  for (const std::string& line : lines) {
    required += line.starts_with("+    #UNARY#  TYPE_TOP") ? 1 : 0;
    EXPECT_TRUE(line.starts_with("+    #UNARY#") || line.starts_with("-    #UNARY#")) << line;
  }
  EXPECT_EQ(required, 1);
  EXPECT_GT(lines.size(), 40u);
  std::filesystem::remove_all(folder);
}

TEST(Grammar, IsTheSinkOfTheCorpusReader) {
  World w;
  const auto file = std::filesystem::temp_directory_path() / "ccgi_grammar_test_sink.json";
  std::ofstream(file, std::ios::binary)
      << R"({"words":[{"word":"Dogs","pos":"NNS","supertags":["N"]},{"word":"bark","pos":"VBP","supertags":["S\\N","S"]},{"word":"!","pos":"."}]})"
      << "\n";
  data::Sentences corpus(w.context(), 1, 20, {file.string()});
  const data::Sentence* sentence = corpus.next();
  ASSERT_NE(sentence, nullptr);
  ASSERT_TRUE(sentence->get(1).categories());
  EXPECT_EQ(*sentence->get(1).categories(), (std::vector<std::int64_t>{S.backward(N).id(), S.id()}));
  EXPECT_NE(w.grammar.find_category(S.backward(N).id()), nullptr);
  // The punctuation mark became a category with its own production.
  const auto mark = w.grammar.atoms().find("!");
  ASSERT_TRUE(mark);
  EXPECT_TRUE(w.grammar.atoms().is_punctuation(*mark));
  EXPECT_TRUE(w.grammar.get_rule(Category(*mark).id(), w.grammar.lex("!"), RuleType::PRODUCTION, false));
  EXPECT_THROW(w.grammar.supertag("X/X", false), grammar::GrammarError);
  std::filesystem::remove(file);
}

// ------------------------------------------------------------ induction

TEST(Grammar, EnglishSeedsApart) {
  const Category np(ccg::atom::NP);
  const Category pp(ccg::atom::PP);
  {
    World w;  // PP alone: prepositions take N
    w.configuration.english_pp_seeds = true;
    w.grammar.init();
    Grammar& g = w.grammar;
    const std::int64_t in = g.lex("IN");
    EXPECT_TRUE(g.rules(in).contains(Rule::unary(pp.id(), in, RuleType::PRODUCTION)));
    EXPECT_TRUE(g.rules(in).contains(Rule::unary(pp.forward(N).id(), in, RuleType::PRODUCTION)));
    EXPECT_FALSE(g.rules(in).contains(Rule::unary(pp.forward(np).id(), in, RuleType::PRODUCTION)));
    EXPECT_FALSE(g.rules(g.lex("PRP")).contains(Rule::unary(np.id(), g.lex("PRP"), RuleType::PRODUCTION)));
  }
  {
    World w;  // NP alone: nothing for prepositions
    w.configuration.english_np_seeds = true;
    w.grammar.init();
    Grammar& g = w.grammar;
    const std::int64_t in = g.lex("IN");
    EXPECT_TRUE(g.rules(g.lex("PRP")).contains(Rule::unary(np.id(), g.lex("PRP"), RuleType::PRODUCTION)));
    EXPECT_FALSE(g.rules(in).contains(Rule::unary(pp.forward(np).id(), in, RuleType::PRODUCTION)));
    EXPECT_FALSE(g.rules(in).contains(Rule::unary(pp.forward(N).id(), in, RuleType::PRODUCTION)));
  }
  {
    World w;  // both: prepositions take NP
    w.configuration.english_np_seeds = true;
    w.configuration.english_pp_seeds = true;
    w.grammar.init();
    Grammar& g = w.grammar;
    const std::int64_t in = g.lex("IN");
    EXPECT_TRUE(g.rules(in).contains(Rule::unary(pp.forward(np).id(), in, RuleType::PRODUCTION)));
    EXPECT_FALSE(g.rules(in).contains(Rule::unary(pp.forward(N).id(), in, RuleType::PRODUCTION)));
  }
}

// "The dog": a determiner the tag set knows nothing about, before a noun.
data::Sentence the_dog(World& w) {
  data::Sentence sentence(w.configuration);
  sentence.add_word("1\tThe\t_\tDT\tDT\tDET", w.context());
  sentence.add_word("2\tdog\t_\tNN\tNN\tNOUN", w.context());
  sentence.compute_first_and_last(w.tagset);
  return sentence;
}

TEST(Induction, WordsOfTheManualLexiconKeepTheirCategories) {
  const data::Pos dt = [] {
    World w;
    return *w.tagset.find("DT");
  }();
  const std::set<data::Pos> all = [] {
    World w;
    const auto tags = w.tagset.tags();
    return std::set<data::Pos>(tags.begin(), tags.end());
  }();

  World plain;
  plain.grammar.init();
  grammar::collect_seeds(plain.grammar);
  const data::Sentence without = the_dog(plain);
  EXPECT_EQ(plain.grammar.manual_categories(without.get(0)), nullptr);
  EXPECT_FALSE(plain.grammar.manual_category_set(without.get(0)));
  grammar::induce_from_tags(plain.grammar, without, all);
  EXPECT_FALSE(plain.grammar.new_lex_cats()[dt].empty());  // N/N for the determiner

  World manual;
  manual.configuration.manual_lexicon = {{"the", {"S/S"}}};
  manual.grammar.init();
  grammar::collect_seeds(manual.grammar);
  const data::Sentence with = the_dog(manual);
  const data::Pos nn = *manual.tagset.find("NN");
  ASSERT_NE(manual.grammar.manual_categories(with.get(0)), nullptr);  // "The" is "the"
  EXPECT_EQ(manual.grammar.manual_categories(with.get(1)), nullptr);
  EXPECT_EQ(*manual.grammar.manual_category_set(with.get(0)), (CategorySet{modifier(S.forward(S))}));
  grammar::induce_from_tags(manual.grammar, with, all);
  // Nothing is induced for the word, and its neighbour sees S/S, not the categories of DT.
  EXPECT_TRUE(manual.grammar.new_lex_cats()[dt].empty());
  EXPECT_TRUE(manual.grammar.new_lex_cats()[nn].contains(modifier(modifier(S.forward(S)).backward(modifier(S.forward(S))))));

  manual.configuration.manual_lexicon = {{"the", {"no category ("}}};
  EXPECT_THROW((void)manual.grammar.manual_category_set(with.get(0)), grammar::GrammarError);
}

TEST(Induction, OkArgument) {
  Configuration c;
  const Category s_f_n = S.forward(N);
  const Category s_b_n = S.backward(N);
  Category n_conj = N;
  n_conj.has_conj = true;
  EXPECT_FALSE(grammar::ok_argument(c, S, n_conj));
  c.max_arity = 2;
  EXPECT_FALSE(grammar::ok_argument(c, s_f_n.forward(s_f_n), N));
  c.max_arity = 3;
  EXPECT_FALSE(grammar::ok_argument(c, modifier(N.forward(N)), modifier(N.forward(N))));
  EXPECT_FALSE(grammar::ok_argument(c, N, N));
  EXPECT_FALSE(grammar::ok_argument(c, N, S));  // N takes no arguments
  EXPECT_TRUE(grammar::ok_argument(c, S, N));
  EXPECT_FALSE(grammar::ok_argument(c, S, Category(ccg::atom::conj)));
  c.complex_args = true;
  EXPECT_FALSE(grammar::ok_argument(c, S, s_f_n));  // atoms take atoms
  EXPECT_TRUE(grammar::ok_argument(c, s_f_n, N));
  EXPECT_FALSE(grammar::ok_argument(c, s_f_n.forward(s_f_n), s_f_n));  // one complex argument at most
  // Categories that contain modifiers are limited by maxModArity.
  const Category n_b_n = N.backward(N);
  EXPECT_TRUE(grammar::ok_argument(c, n_b_n.backward(n_b_n), N));
  EXPECT_FALSE(grammar::ok_argument(c, modifier(modifier(n_b_n).backward(modifier(n_b_n))), N));
  // Control verbs
  EXPECT_TRUE(grammar::ok_argument(c, s_b_n, s_f_n));
  EXPECT_TRUE(grammar::ok_argument(c, s_b_n, s_b_n));
  EXPECT_TRUE(grammar::ok_argument(c, s_b_n.forward(N), s_b_n));
  c.max_arity = 4;
  EXPECT_FALSE(grammar::ok_argument(c, s_b_n.backward(s_b_n), s_b_n.backward(s_b_n)));
  c.complex_args = false;
  EXPECT_FALSE(grammar::ok_argument(c, s_b_n, s_b_n));
  c.complex_args = true;
  EXPECT_FALSE(grammar::ok_argument(c, s_b_n, modifier(n_b_n)));  // modifiers are not arguments
  // S|NP is a complex argument like S|N; other complex categories are not.
  const Category np(ccg::atom::NP);
  EXPECT_TRUE(grammar::ok_argument(c, S.backward(np), S.backward(np)));
  EXPECT_TRUE(grammar::ok_argument(c, s_b_n, S.forward(np)));
  EXPECT_FALSE(grammar::ok_argument(c, s_b_n, S.forward(S)));
  EXPECT_FALSE(grammar::ok_argument(c, s_b_n, np.forward(N)));
}

TEST(Induction, Modify) {
  Configuration c;
  CategorySet out;
  const Category n_f_n = modifier(N.forward(N));
  grammar::right_modify(c, out, N);
  EXPECT_TRUE(out.contains(n_f_n));
  grammar::right_modify(c, out, n_f_n);
  const Category second = modifier(n_f_n.forward(n_f_n));
  EXPECT_TRUE(out.contains(second));
  // (S/N)/(S/N) is not a modifier
  grammar::right_modify(c, out, S.forward(N));
  EXPECT_EQ(out.size(), 2u);
  c.max_mod_arity = 2;
  grammar::right_modify(c, out, second);
  EXPECT_EQ(out.size(), 2u);
  c.max_mod_arity = 3;
  grammar::right_modify(c, out, second);
  EXPECT_TRUE(out.contains(modifier(second.forward(second))));

  CategorySet left;
  grammar::left_modify(c, left, N);
  EXPECT_TRUE(left.contains(modifier(N.backward(N))));
  grammar::left_modify(c, left, S.backward(N));
  grammar::left_modify(c, left, Category(ccg::atom::conj));  // no conj\conj
  EXPECT_EQ(left.size(), 1u);
}

TEST(Induction, Arguments) {
  Configuration c;
  const Category s_b_n = S.backward(N);
  const Category s_f_n = S.forward(N);
  CategorySet out;
  grammar::right_arg(c, out, s_b_n, N);
  grammar::right_arg(c, out, s_b_n, S);
  const Category n_b_n = modifier(N.backward(N));
  grammar::right_arg(c, out, n_b_n, N);
  const Category s_b_s = modifier(S.backward(S));
  grammar::right_arg(c, out, s_b_s, N);
  EXPECT_EQ(out, (CategorySet{s_b_n.forward(N), s_b_n.forward(S), n_b_n.forward(N), s_b_s.forward(N)}));

  CategorySet left;
  // (S/N)\N would duplicate (S\N)/N
  grammar::left_arg(c, left, N, s_f_n);
  grammar::left_arg(c, left, S, s_f_n);
  EXPECT_TRUE(left.empty());
  // (N/N)\N only on request
  const Category n_f_n = modifier(N.forward(N));
  const Category s_f_s = modifier(S.forward(S));
  grammar::left_arg(c, left, N, n_f_n);
  grammar::left_arg(c, left, S, s_f_s);
  EXPECT_TRUE(left.empty());
  c.allow_xbxbx = true;
  grammar::left_arg(c, left, N, n_f_n);
  grammar::left_arg(c, left, N, s_f_s);
  EXPECT_EQ(left, (CategorySet{n_f_n.backward(N), s_f_s.backward(N)}));
}

TEST(Induction, ValidCategory) {
  Configuration c;
  const Category s_b_n = S.backward(N);
  EXPECT_TRUE(grammar::valid_category(c, s_b_n.forward(N).forward(N)));
  EXPECT_FALSE(grammar::valid_category(c, s_b_n.forward(N).forward(N).forward(N)));
  const Category n_f_n = modifier(N.forward(N));
  EXPECT_TRUE(grammar::valid_category(c, n_f_n.forward(N)));
  EXPECT_FALSE(grammar::valid_category(c, n_f_n.forward(N).forward(N)));
  EXPECT_TRUE(grammar::contains_modifier(n_f_n.forward(N)));
  EXPECT_FALSE(grammar::contains_modifier(s_b_n));
  EXPECT_TRUE(grammar::sentential(s_b_n));
  EXPECT_FALSE(grammar::sentential(N.forward(N)));
  EXPECT_TRUE(grammar::sentential_argument(N.forward(s_b_n)));
  EXPECT_FALSE(grammar::sentential_argument(s_b_n));
}

std::filesystem::path write_tags(const std::vector<std::string>& tags) {
  const auto file = std::filesystem::temp_directory_path() / "ccgi_grammar_test_tags.conll";
  std::ofstream out(file, std::ios::binary);
  for (std::size_t i = 0; i < tags.size(); ++i) {
    out << i + 1 << "\tw\t_\t" << tags[i] << '\t' << tags[i] << "\tX\n";
  }
  return file;
}

CategorySet one_token_verbs(int rounds, const std::vector<std::string>& tags) {
  World w;
  w.grammar.init();
  const auto file = write_tags(tags);
  data::Sentences sentences(w.context(), 1, 10, {file.string()});
  grammar::induce_one_token_at_a_time(w.grammar, sentences, {}, rounds);
  std::filesystem::remove(file);
  return w.grammar.new_lex_cats()[w.tagset.intern("VB")];
}

TEST(Induction, OnlyTheSameOccurrenceAccumulatesArgumentsAcrossRounds) {
  const Category transitive = S.backward(N).forward(N);
  // Each of the two VB tokens sees N on one side only.
  const CategorySet split = one_token_verbs(3, {"NN", "VB", "VB", "NN"});
  EXPECT_TRUE(split.contains(S.backward(N)));
  EXPECT_TRUE(split.contains(S.forward(N)));
  EXPECT_FALSE(split.contains(transitive));
  // A single token with both neighbours combines them in its second round.
  EXPECT_FALSE(one_token_verbs(1, {"NN", "VB", "NN"}).contains(transitive));
  EXPECT_TRUE(one_token_verbs(2, {"NN", "VB", "NN"}).contains(transitive));
}

TEST(Induction, FromTagPairs) {
  World w;
  w.grammar.init();
  const auto file = write_tags({"DT", "NN", "VBD", "CC", "VBD"});
  data::Sentences sentences(w.context(), 1, 10, {file.string()});
  grammar::collect_seeds(w.grammar);
  const std::vector<data::Pos> tags = w.tagset.tags();
  const data::Sentence* sentence = sentences.next();
  ASSERT_NE(sentence, nullptr);
  grammar::induce_from_tags(w.grammar, *sentence, {tags.begin(), tags.end()});
  std::filesystem::remove(file);
  const auto fresh = [&](const char* tag) { return w.grammar.new_lex_cats()[w.tagset.intern(tag)]; };
  // The verb takes the noun on its left; nothing is induced across the conjunction.
  EXPECT_EQ(fresh("VBD"), (CategorySet{S.backward(N), modifier(N.backward(N))}));
  // DT is a noun in this tag set: it may modify the noun to its right.
  EXPECT_TRUE(fresh("DT").contains(modifier(N.forward(N))));
  EXPECT_TRUE(fresh("NN").contains(modifier(S.forward(S))));
  EXPECT_TRUE(fresh("CC").empty());
  // Only the requested tags are extended.
  w.grammar.new_lex_cats().clear();
  grammar::induce_from_tags(w.grammar, *sentence, {w.tagset.intern("VBD")});
  EXPECT_TRUE(fresh("NN").empty());
  EXPECT_FALSE(fresh("VBD").empty());
}

// ----------------------------------------------------------- combinator

TEST(Combinator, BasicRules) {
  World w;
  Grammar& g = w.grammar;
  g.init();
  const Category s_b_n = S.backward(N);
  const Category transitive = s_b_n.forward(N);
  auto rule = grammar::induce_rule(g, Action::B0, transitive, N);
  ASSERT_TRUE(rule);
  EXPECT_EQ(rule->type, RuleType::FW_APPLY);
  EXPECT_EQ(g.category(rule->a), s_b_n);
  EXPECT_EQ(g.combination(transitive.id(), N.id()), Valid::Unused);
  rule = grammar::induce_rule(g, Action::B0, N, s_b_n);
  ASSERT_TRUE(rule);
  EXPECT_EQ(rule->type, RuleType::BW_APPLY);
  // Nothing combines N with N, and the grammar remembers.
  EXPECT_FALSE(grammar::induce_rule(g, Action::B2, N, N));
  EXPECT_EQ(g.combination(N.id(), N.id()), Valid::Invalid);
  // Composition needs more than B0, and B1Mod needs a modifier as primary functor.
  const Category s_f_s = modifier(S.forward(S));
  EXPECT_FALSE(grammar::induce_rule(g, Action::B0, s_f_s, S.forward(N)));
  rule = grammar::induce_rule(g, Action::B1Mod, s_f_s, S.forward(N));
  ASSERT_TRUE(rule);
  EXPECT_EQ(rule->type, RuleType::FW_COMPOSE);
  EXPECT_EQ(rule->head, grammar::RuleDirection::Right);
  EXPECT_FALSE(grammar::induce_rule(g, Action::B1Mod, S.forward(S), S.forward(N)));
  rule = grammar::induce_rule(g, Action::B2, s_f_s, transitive);
  ASSERT_TRUE(rule);
  EXPECT_EQ(rule->type, RuleType::FW_2_COMPOSE);
  EXPECT_EQ(rule->arity, 2);
  EXPECT_FALSE(grammar::induce_rule(g, Action::B1, s_f_s, transitive));
}

TEST(Combinator, CoordinationAndPunctuation) {
  World w;
  Grammar& g = w.grammar;
  g.init();
  const Category conj(ccg::atom::conj);
  const Category comma(*g.atoms().find(","));
  Category n_conj = N;
  n_conj.has_conj = true;
  auto rule = grammar::induce_rule(g, Action::B0, conj, N);
  ASSERT_TRUE(rule);
  EXPECT_EQ(rule->type, RuleType::FW_CONJOIN);
  EXPECT_EQ(g.category(rule->a), n_conj);
  rule = grammar::induce_rule(g, Action::B0, N, n_conj);
  ASSERT_TRUE(rule);
  EXPECT_EQ(rule->type, RuleType::BW_CONJOIN);
  EXPECT_EQ(g.category(rule->a), N);
  EXPECT_FALSE(grammar::induce_rule(g, Action::B0, n_conj, N));  // X[conj] is the right child
  rule = grammar::induce_rule(g, Action::B0, comma, N);
  ASSERT_TRUE(rule);
  EXPECT_EQ(rule->type, RuleType::FW_PUNCT);
  rule = grammar::induce_rule(g, Action::B0, N, comma);
  ASSERT_TRUE(rule);
  EXPECT_EQ(rule->type, RuleType::BW_PUNCT);
  EXPECT_EQ(rule->head, grammar::RuleDirection::Left);
  EXPECT_FALSE(grammar::induce_rule(g, Action::B0, comma, conj));
}

TEST(Combinator, CanCombineUsesWhatTheGrammarKnows) {
  World w;
  Grammar& g = w.grammar;
  g.init();
  const std::int64_t verb = g.nt(S.backward(N));
  const std::int64_t n = N.id();
  EXPECT_FALSE(grammar::can_combine(g, n, verb, Action::Test));  // unknown pairs are not tried when testing
  EXPECT_TRUE(grammar::can_combine(g, n, verb, Action::B1));
  EXPECT_EQ(g.combination(n, verb), Valid::Unused);
  EXPECT_FALSE(grammar::can_combine(g, n, verb, Action::Test));  // seen, but never used in a parse
  g.set_combination(n, verb, Valid::Valid);
  EXPECT_TRUE(grammar::can_combine(g, n, verb, Action::Test));
  EXPECT_FALSE(grammar::can_combine(g, n, n, Action::B1));
  EXPECT_EQ(g.combination(n, n), Valid::Invalid);
}

TEST(Combinator, TreebankProductions) {
  World w;
  Grammar& g = w.grammar;
  const auto cat = [&g](const char* text) { return *g.parse(text); };
  // Features are ignored when matching, N and NP are identified.
  Rule rule = grammar::create_supervised_rule(g, cat("S[dcl]\\NP"), cat("(S[dcl]\\NP)/NP"), cat("N"));
  EXPECT_EQ(rule.type, RuleType::FW_APPLY);
  EXPECT_EQ(g.combination(rule.b, rule.c), Valid::Valid);
  rule = grammar::create_supervised_rule(g, cat("S[dcl]"), cat("NP"), cat("S[dcl]\\NP"));
  EXPECT_EQ(rule.type, RuleType::BW_APPLY);
  rule = grammar::create_supervised_rule(g, cat("(S\\NP)/NP"), cat("(S\\NP)/(S\\NP)"), cat("(S\\NP)/NP"));
  EXPECT_EQ(rule.type, RuleType::FW_COMPOSE);
  // What no combinator explains becomes a type change.
  rule = grammar::create_supervised_rule(g, cat("NP\\NP"), cat("S[dcl]/NP"), cat("PP"));
  EXPECT_EQ(rule.type, RuleType::FW_TYPECHANGE);
  // Unary rules
  Rule unary = grammar::create_unary_induction_rule(g, cat("S/(S\\NP)"), cat("NP"));
  EXPECT_EQ(unary.type, RuleType::FW_TYPERAISE);
  unary = grammar::create_unary_induction_rule(g, cat("S\\(S/NP)"), cat("NP"));
  EXPECT_EQ(unary.type, RuleType::BW_TYPERAISE);
  unary = grammar::create_unary_induction_rule(g, Category(ccg::atom::TOP), cat("S[dcl]"));
  EXPECT_EQ(unary.type, RuleType::TYPE_TOP);
  unary = grammar::create_unary_induction_rule(g, cat("NP"), cat("N"));
  EXPECT_EQ(unary.type, RuleType::TYPE_CHANGE);
}

}  // namespace
